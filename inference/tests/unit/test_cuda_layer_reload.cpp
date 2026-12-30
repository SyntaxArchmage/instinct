#include "qwen3.8-27b/cuda/paged_model.h"
#include "cuda_fixture.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cuda_profiler_api.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>

int main() {
#ifndef INSTINCT_LAYER_RELOAD
    return 77;
#else
    if (!std::getenv("INSTINCT_TEST_MODEL")) return 77;
    return instinct::test::run_cuda_test("CUDA layer reload", [] {
        const char* path = std::getenv("INSTINCT_TEST_MODEL");
        using namespace instinct::models::qwen38::cuda;
        instinct::loader::GgufError gguf_error;
        auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path), &gguf_error);
        CHECK(gguf.has_value());
        instinct::loader::MappedFile file{std::filesystem::path(path)};
        std::string error;
        auto model = DeviceModel::load(*gguf, file, &error);
        CHECK(model.has_value());
        if (std::getenv("INSTINCT_TEST_RELOAD_PROFILE")) {
            auto paged = PagedDeviceModel::create(std::move(*model), 128, 0, 2, &error,
                                                  78464, std::size_t{1} << 30);
            CHECK(paged.has_value());
            std::vector<float> expected(paged->config().vocab_size), actual(expected.size());
            auto source = paged->new_state();
            std::vector<std::int32_t> prompt(32768), suffix(128);
            for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + i;
            for (std::size_t i = 0; i < suffix.size(); ++i) suffix[i] = 180000 + i;
            const bool backup_profile = std::getenv("INSTINCT_TEST_BACKUP_PROFILE") != nullptr;
            for (std::size_t i = 0; i < prompt.size(); i += 128) {
                if (backup_profile && i == prompt.size() - 2048) {
                    CHECK(cudaProfilerStart() == cudaSuccess);
                }
                CHECK(paged->forward(prompt.data() + i, 128, &source, actual.data(), &error));
            }
            if (backup_profile) {
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                CHECK(cudaProfilerStop() == cudaSuccess);
                std::cout << "Backup profile capture finished; this mode does not check output parity\n";
                return;
            }
            auto reference = paged->new_state();
            CHECK(paged->clone_state(source, &reference));
            const bool resident_profile = std::getenv("INSTINCT_TEST_RESIDENT_PROFILE") != nullptr;
            if (resident_profile) {
                PagedDeviceModel::Snapshot snapshot;
                CHECK(paged->save_state(reference, &snapshot));
                CHECK(paged->forward(suffix.data(), 128, &reference, expected.data(), &error));
                CHECK(paged->restore_state(&reference, snapshot));
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                CHECK(cudaProfilerStart() == cudaSuccess);
            }
            CHECK(paged->forward(suffix.data(), 128, &reference, expected.data(), &error));
            if (resident_profile) {
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                CHECK(cudaProfilerStop() == cudaSuccess);
            }
            DeviceHostImage image;
            CHECK(paged->offload_state(source, &image));
            reference = paged->new_state();
            source = paged->new_state();
            CHECK(paged->reload_state(image, &source));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            if (!resident_profile) CHECK(cudaProfilerStart() == cudaSuccess);
            CHECK(paged->forward(suffix.data(), 128, &source, actual.data(), &error));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            if (!resident_profile) CHECK(cudaProfilerStop() == cudaSuccess);
            CHECK(actual == expected);
            return;
        }
        auto paged = PagedDeviceModel::create(std::move(*model), 4, 0, 2, &error, 32,
                                              std::size_t{1} << 30);
        CHECK(paged.has_value());
        const int vocab = static_cast<int>(paged->config().vocab_size);
        const std::int32_t prompt[] = {1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007};
        std::vector<float> logits(vocab), expected(vocab), actual(vocab);
        DeviceHostImage image;
        auto source = paged->new_state();
        CHECK(paged->forward(prompt, 8, &source, logits.data(), &error));
#ifdef INSTINCT_PROACTIVE_BACKUP
        CHECK(source.device.paged->append_extent);
        CHECK(source.device.paged->append_extent->used == 2);
        auto backed_up = source.device.paged->append_extent->buffer;
        {
            auto fork_a = paged->new_state(), fork_b = paged->new_state();
            CHECK(paged->clone_state(source, &fork_a));
            CHECK(paged->clone_state(source, &fork_b));
            CHECK(fork_a.device.paged->append_extent == fork_b.device.paged->append_extent);
            const std::int32_t suffix_a[] = {42, 43, 44, 45};
            const std::int32_t suffix_b[] = {46, 47, 48, 49};
            CHECK(paged->forward(suffix_a, 4, &fork_a, actual.data(), &error));
            CHECK(paged->forward(suffix_b, 4, &fork_b, actual.data(), &error));
            DeviceHostImage image_a, image_b;
            CHECK(paged->offload_state(fork_a, &image_a));
            CHECK(paged->offload_state(fork_b, &image_b));
            CHECK(image_a.blocks[2]->extent == backed_up);
            CHECK(image_b.blocks[2]->extent == backed_up);
            CHECK(image_a.blocks[2]->extent_index == 2);
            CHECK(image_b.blocks[2]->extent_index == 3);
            CHECK(source.device.paged->append_extent->used == 4);
            fork_a = paged->new_state();
            CHECK(paged->reload_state(image_a, &fork_a));
            CHECK(fork_a.device.paged->append_extent == image_a.append_extent);
            CHECK(paged->forward(suffix_a, 4, &fork_a, actual.data(), &error));
            DeviceHostImage extended;
            CHECK(paged->offload_state(fork_a, &extended));
            CHECK(extended.blocks[3]->extent == backed_up);
            CHECK(extended.blocks[3]->extent_index == 4);
            CHECK(image_a.blocks[2]->extent_index == 2);
            CHECK(source.device.paged->append_extent->used == 5);
        }
#endif
        auto reference = paged->new_state();
        CHECK(paged->clone_state(source, &reference));
        CHECK(paged->decode(42, &reference, expected.data(), &error));
        CHECK(paged->offload_state(source, &image));
#ifdef INSTINCT_PROACTIVE_BACKUP
        CHECK(image.blocks[0]->extent == backed_up);
        CHECK(image.blocks[1]->extent == backed_up);
        CHECK(image.blocks[0]->extent_index == 0);
        CHECK(image.blocks[1]->extent_index == 1);
        backed_up.reset();
#endif
        reference = paged->new_state();
        source = paged->new_state();
        CHECK(paged->free_blocks() == 8);

        auto first = paged->new_state();
        auto shared = paged->new_state();
        CHECK(paged->reload_state(image, &first));
        CHECK(first.device.paged->reload);
        CHECK(paged->reload_state(image, &shared));
        CHECK(first.device.paged->blocks == shared.device.paged->blocks);
        CHECK(paged->decode(42, &shared, actual.data(), &error));
        CHECK(actual == expected);
        CHECK(paged->decode(42, &first, actual.data(), &error));
        CHECK(actual == expected);
        first = paged->new_state();
        shared = paged->new_state();
        CHECK(paged->free_blocks() == 8);

        CHECK(paged->reload_state(image, &first));
        CHECK(paged->clone_state(first, &shared));
        CHECK(first.device.paged->reload == shared.device.paged->reload);
        first = paged->new_state();
        CHECK(paged->decode(42, &shared, actual.data(), &error));
        CHECK(actual == expected);
        DeviceHostImage partial;
        CHECK(paged->offload_state(shared, &partial));
        CHECK(paged->decode(43, &shared, expected.data(), &error));
        shared = paged->new_state();
        CHECK(paged->free_blocks() == 8);

        CHECK(paged->reload_state(partial, &first));
        CHECK(paged->clone_state(first, &shared));
        CHECK(first.device.paged->blocks.back() != shared.device.paged->blocks.back());
        CHECK(paged->decode(43, &first, actual.data(), &error));
        CHECK(actual == expected);
        CHECK(paged->decode(43, &shared, actual.data(), &error));
        CHECK(actual == expected);
        first = paged->new_state();
        shared = paged->new_state();
        CHECK(paged->free_blocks() == 8);

        std::stringstream stream;
        CHECK(PagedDeviceModel::write_host_image(stream, image));
        DeviceHostImage loaded;
        CHECK(PagedDeviceModel::read_host_image(stream, &loaded));
        CHECK(paged->reload_state(loaded, &first));
        DeviceSnapshot snapshot;
        CHECK(paged->save_state(first, &snapshot));
        CHECK(paged->decode(42, &first, expected.data(), &error));
        CHECK(paged->restore_state(&first, snapshot));
        CHECK(paged->decode(42, &first, actual.data(), &error));
        CHECK(actual == expected);
        first = paged->new_state();
        CHECK(paged->free_blocks() == 8);
    });
#endif
}
