#include "qwen3.8-27b/cuda/paged_model.h"
#include "cuda_fixture.h"
#include "loader/file.h"
#include "loader/gguf.h"

#include <cuda_profiler_api.h>

#include <cstdlib>
#include <filesystem>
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
                                                  40960, std::size_t{1} << 30);
            CHECK(paged.has_value());
            std::vector<float> expected(paged->config().vocab_size), actual(expected.size());
            auto source = paged->new_state();
            std::vector<std::int32_t> prompt(32768), suffix(128);
            for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1000 + i;
            for (std::size_t i = 0; i < suffix.size(); ++i) suffix[i] = 180000 + i;
            for (std::size_t i = 0; i < prompt.size(); i += 128) {
                CHECK(paged->forward(prompt.data() + i, 128, &source, actual.data(), &error));
            }
            auto reference = paged->new_state();
            CHECK(paged->clone_state(source, &reference));
            CHECK(paged->forward(suffix.data(), 128, &reference, expected.data(), &error));
            DeviceHostImage image;
            CHECK(paged->offload_state(source, &image));
            reference = paged->new_state();
            source = paged->new_state();
            CHECK(paged->reload_state(image, &source));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(cudaProfilerStart() == cudaSuccess);
            CHECK(paged->forward(suffix.data(), 128, &source, actual.data(), &error));
            CHECK(cudaDeviceSynchronize() == cudaSuccess);
            CHECK(cudaProfilerStop() == cudaSuccess);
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
        auto reference = paged->new_state();
        CHECK(paged->clone_state(source, &reference));
        CHECK(paged->decode(42, &reference, expected.data(), &error));
        CHECK(paged->offload_state(source, &image));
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
