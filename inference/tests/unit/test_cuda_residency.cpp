#include "qwen3.8-27b/cuda/paged_model.h"
#include "cuda_fixture.h"
#include "loader/file.h"
#include "loader/gguf.h"
#include "frontend/prefill_cache.h"

#include <cstdlib>
#include <filesystem>
#include <sstream>

int main() {
#ifndef INSTINCT_KV_RESIDENCY
    return 77;
#else
    if (!std::getenv("INSTINCT_TEST_MODEL")) return 77;
    return instinct::test::run_cuda_test("CUDA KV residency", [] {
        using namespace instinct::models::qwen38::cuda;
        const char* path = std::getenv("INSTINCT_TEST_MODEL");
        instinct::loader::GgufError gguf_error;
        auto gguf = instinct::loader::parse_gguf(std::filesystem::path(path), &gguf_error);
        CHECK(gguf.has_value());
        instinct::loader::MappedFile file{std::filesystem::path(path)};
        std::string error;
        auto model = DeviceModel::load(*gguf, file, &error);
        CHECK(model.has_value());
        {
            auto state = model->new_state();
            const std::int32_t tokens[] = {1000, 1001, 1002, 1003};
            std::vector<float> expected(model->config().vocab_size), actual(expected.size());
            CHECK(model->forward(tokens, 4, &state, actual.data(), &error));
            DeviceHostImage image;
            CHECK(model->offload_state_async(state, &image));
            CHECK(DeviceModel::sync_host_images());
            for (const auto& layer : image.layers) {
                CHECK(!layer.window.pageable() && !layer.recurrent.pageable());
            }
            CHECK(model->decode(42, &state, expected.data(), &error));
            auto restored = model->new_state();
            CHECK(model->reload_state(image, &restored));
            CHECK(model->decode(42, &restored, actual.data(), &error));
            CHECK(actual == expected);
        }
        auto paged = PagedDeviceModel::create(std::move(*model), 4, 0, 4, &error, 32,
                                              std::size_t{1} << 30);
        CHECK(paged.has_value());
        paged->enable_residency_cache();
        const int vocab = paged->config().vocab_size;
        std::vector<float> expected(vocab), actual(vocab);
        const std::int32_t prompt[] = {1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007};
        auto a = paged->new_state();
        CHECK(paged->forward(prompt, 8, &a, actual.data(), &error));
        CHECK(paged->cache_state(&a));
        CHECK(a.cached_kv && paged->cached_blocks() == 2);
        auto b = paged->new_state(), c = paged->new_state();
        const std::int32_t suffix_b[] = {42, 43, 44, 45};
        const std::int32_t suffix_c[] = {46, 47, 48, 49};
        CHECK(paged->clone_state(a, &b));
        CHECK(paged->forward(suffix_b, 4, &b, actual.data(), &error));
        {
            auto reference = paged->new_state();
            CHECK(paged->clone_state(b, &reference));
            CHECK(paged->decode(42, &reference, expected.data(), &error));
        }
        CHECK(paged->cache_state(&b));
        CHECK(paged->clone_state(a, &c));
        CHECK(paged->forward(suffix_c, 4, &c, actual.data(), &error));
        CHECK(paged->cache_state(&c));
        CHECK(paged->cached_blocks() == 4);
        const std::int32_t other[] = {2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007,
                                      2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015};
        auto d = paged->new_state(), e = paged->new_state();
        CHECK(paged->forward(other, 16, &d, actual.data(), &error));
        CHECK(paged->cache_state(&d));
        CHECK(paged->forward(other + 8, 8, &e, actual.data(), &error));
        CHECK(paged->cache_state(&e));
        CHECK(paged->cached_blocks() == 8);
        CHECK(paged->free_blocks() == 0);
        CHECK(paged->residency_boundary(b) == 2);
        CHECK(paged->allocation_blocks(b).size() == 2);  // evicted tail earns no credit
        {
            auto query = paged->new_state();
            CHECK(paged->clone_state(b, &query));
            CHECK(paged->allocation_blocks(b) == paged->allocation_blocks(query));
            CHECK(!a.device.paged && !b.device.paged && !c.device.paged);
            CHECK(paged->decode(42, &query, actual.data(), &error));
            CHECK(actual == expected);
            CHECK(b.cached_kv && c.cached_kv && a.cached_kv);
        }
        a = paged->new_state(); b = paged->new_state(); c = paged->new_state();
        d = paged->new_state(); e = paged->new_state();
        CHECK(paged->cached_blocks() == 0);
        CHECK(paged->free_blocks() == 8);
        {
            // An early checkpoint shares immutable full blocks with the first
            // branch as it continues, and with subsequent forks of the anchor.
            auto first = paged->new_state(), anchor = paged->new_state();
            CHECK(paged->forward(prompt, 4, &first, actual.data(), &error));
            const int shared_id = first.device.paged->blocks.front();
            CHECK(paged->clone_state(first, &anchor));
            CHECK(anchor.device.paged->blocks.front() == shared_id);
            CHECK(paged->cache_state(&anchor));
            CHECK(paged->forward(prompt + 4, 4, &first, actual.data(), &error));
            CHECK(paged->cache_state(&first));
            CHECK(first.cached_kv->blocks.front() == anchor.cached_kv->blocks.front());
            CHECK(paged->allocation_blocks(first).size() == 2);
            CHECK(paged->allocation_blocks(anchor) == std::vector<int>{shared_id});
            auto fork = paged->new_state();
            CHECK(paged->clone_state(anchor, &fork));
            CHECK(fork.device.paged->blocks.front() == shared_id);
            CHECK(paged->allocation_blocks(fork) == std::vector<int>{shared_id});
            CHECK(paged->forward(suffix_b, 4, &fork, actual.data(), &error));
            CHECK(paged->cache_state(&fork));
            CHECK(fork.cached_kv->blocks.front() == anchor.cached_kv->blocks.front());
            auto reference = paged->new_state(), restored = paged->new_state();
            CHECK(paged->forward(prompt, 8, &reference, actual.data(), &error));
            CHECK(paged->decode(42, &reference, expected.data(), &error));
            CHECK(paged->clone_state(first, &restored));
            CHECK(paged->decode(42, &restored, actual.data(), &error));
            CHECK(actual == expected);
        }
        CHECK(paged->cached_blocks() == 0 && paged->free_blocks() == 8);
        a = paged->new_state();
        CHECK(paged->forward(prompt, 8, &a, actual.data(), &error));
        CHECK(paged->forward(suffix_b, 1, &a, actual.data(), &error));
        {
            auto reference = paged->new_state();
            CHECK(paged->clone_state(a, &reference));
            CHECK(paged->decode(42, &reference, expected.data(), &error));
        }
        CHECK(paged->cache_state(&a));
        CHECK(paged->cached_blocks() == 2 && paged->free_blocks() == 6);
        DeviceHostImage image;
        CHECK(paged->offload_state(a, &image));
#ifdef INSTINCT_PAGEABLE_ANCHORS
        int pageable_layers = 0;
        for (const auto& layer : image.layers) if (layer.recurrent.size() > 0) {
            CHECK(layer.recurrent.pageable() && layer.window.pageable());
            ++pageable_layers;
        }
        CHECK(pageable_layers > 0);
#endif
        std::stringstream stream;
        CHECK(paged->write_host_image(stream, image));
        DeviceHostImage persisted;
        CHECK(paged->read_host_image(stream, &persisted));
        for (const auto& layer : persisted.layers) CHECK(!layer.recurrent.pageable());
        const auto check_reload = [&](const DeviceHostImage& host) {
            auto query = paged->new_state();
            CHECK(paged->reload_state(host, &query));
            CHECK(paged->decode(42, &query, actual.data(), &error));
            CHECK(actual == expected);
        };
        check_reload(image);
        {
            auto query = paged->new_state();
            CHECK(paged->clone_state(a, &query));
            CHECK(paged->decode(42, &query, actual.data(), &error));
            CHECK(actual == expected);
        }
        check_reload(persisted);
        CHECK(paged->decode(42, &a, actual.data(), &error));
        CHECK(!a.cached_kv && actual == expected);
        a = paged->new_state();
        image = DeviceHostImage{};
        persisted = DeviceHostImage{};
        paged->trim_host_mirrors(0);
        CHECK(paged->cached_blocks() == 0 && paged->free_blocks() == 8);
        {
            instinct::frontend::PrefillCache<PagedDeviceModel> cache(64, 8);
            cache.set_host_budget(64);
            cache.set_host_over_budget([&] {
                paged->trim_host_mirrors(0);
                return PagedDeviceModel::host_image_bytes() > 0;
            });
            instinct::frontend::Session<PagedDeviceModel> session(*paged, 1, -1, {});
            CHECK(session.prefill(prompt, 8, true, &error));
            CHECK(!cache.store(std::move(session), prompt, 8));
            CHECK(cache.entries() == 0 && paged->cached_blocks() == 0);
            CHECK(paged->free_blocks() == 8);
        }
        {
            instinct::frontend::PrefillCache<PagedDeviceModel> cache(64, 8);
            cache.set_host_budget(64);
            instinct::frontend::Session<PagedDeviceModel> first(*paged, 1, -1, {});
            CHECK(first.prefill(prompt, 8, true, &error));
            CHECK(cache.store(std::move(first), prompt, 8));
            const auto bytes = PagedDeviceModel::host_image_bytes();
            CHECK(bytes > 0);
            cache.set_host_over_budget([&, bytes] {
                paged->trim_host_mirrors(bytes);
                return PagedDeviceModel::host_image_bytes() > bytes;
            });
            instinct::frontend::Session<PagedDeviceModel> second(*paged, 1, -1, {});
            CHECK(second.prefill(other, 8, true, &error));
            CHECK(cache.store(std::move(second), other, 8));
            CHECK(cache.entries() == 1 && cache.evictions() == 1);
            CHECK(PagedDeviceModel::host_image_bytes() <= bytes);
        }
        CHECK(paged->cached_blocks() == 0 && paged->free_blocks() == 8);
        paged->print_residency_stats();
    });
#endif
}
