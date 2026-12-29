#include "qwen3.8-27b/cuda/model.h"
#include "qwen3.8-27b/cuda/paged_kv.h"
#include "qwen3.8-27b/cuda/paged_reload.h"
#include "cuda_fixture.h"

#include <cstring>
#include <memory>
#include <sstream>

int main() {
    return instinct::test::run_cuda_test("CUDA host extents", [] {
        using namespace instinct::models::qwen38::cuda;
        DevicePagedKvPool pool;
        pool.block_tokens = 4;
        pool.blocks = 8;
        pool.kv_dim = 32;
        pool.layers.resize(2);
        for (auto& layer : pool.layers) {
            CHECK(layer.k.allocate(pool.layer_bytes()));
            CHECK(layer.v.allocate(pool.layer_bytes()));
        }
        const std::size_t slab_bytes = pool.block_slab_bytes();
        auto extent = std::make_shared<instinct::runtime::cuda::PinnedBuffer>();
        CHECK(extent->allocate(3 * pool.block_bytes()));
        for (int slab = 0; slab < 4; ++slab) {
            for (int block = 0; block < 3; ++block) {
                std::memset(static_cast<char*>(extent->data()) + (slab * 3 + block) * slab_bytes,
                            slab * 3 + block + 1, slab_bytes);
            }
        }
        CHECK(pool.copy_extent(2, 3, extent->data(), 3, 0, false));
        CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
        CHECK(!pool.copy_extent(6, 3, extent->data(), 3, 0, false));
        CHECK(!pool.copy_extent(2, 3, extent->data(), 3, 1, false));
        CHECK(!pool.copy_extent(2, 0, extent->data(), 3, 0, false));

        DeviceHostImage image;
        DeviceHostImage legacy;
        image.length = legacy.length = 12;
        for (int index = 0; index < 3; ++index) {
            auto block = std::make_shared<HostKvBlock>();
            block->extent = extent;
            block->extent_blocks = 3;
            block->extent_index = index;
            block->slab_bytes = slab_bytes;
            image.blocks.push_back(block);
            auto copy = std::make_shared<HostKvBlock>();
            CHECK(copy->rows.allocate(pool.block_bytes()));
            CHECK(pool.copy_block(2 + index, copy->rows.data(), true));
            CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
            for (int slab = 0; slab < 4; ++slab) {
                CHECK(std::memcmp(static_cast<const char*>(copy->rows.data()) + slab * slab_bytes,
                                  block->slab_data(slab), slab_bytes) == 0);
            }
            legacy.blocks.push_back(copy);
        }
        std::stringstream stream;
        std::stringstream legacy_stream;
        CHECK(DeviceModel::write_host_image(stream, image));
        CHECK(DeviceModel::write_host_image(legacy_stream, legacy));
        CHECK(stream.str() == legacy_stream.str());
        DeviceHostImage restored;
        CHECK(DeviceModel::read_host_image(stream, &restored));
        CHECK(restored.blocks.size() == 3);
        for (int index = 0; index < 3; ++index) {
            CHECK(restored.blocks[index]->rows.size() == pool.block_bytes());
            CHECK(std::memcmp(restored.blocks[index]->rows.data(),
                              legacy.blocks[index]->rows.data(), pool.block_bytes()) == 0);
        }
        CHECK(pool.copy_block(7, const_cast<void*>(restored.blocks[1]->rows.data()), false));
        CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
        instinct::runtime::cuda::PinnedBuffer downloaded;
        CHECK(downloaded.allocate(pool.block_bytes()));
        CHECK(pool.copy_block(7, downloaded.data(), true));
        CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
        CHECK(std::memcmp(downloaded.data(), restored.blocks[1]->rows.data(), pool.block_bytes()) == 0);

        bool released = false;
        {
            LayerHostReload reload(&pool, image.blocks, {0, 1, 2}, [&] { released = true; });
            CHECK(reload.wait_layer(0));
            CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
            CHECK(pool.copy_block(0, downloaded.data(), true));
            CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
            CHECK(std::memcmp(downloaded.data(), legacy.blocks[0]->rows.data(), 2 * slab_bytes) == 0);
            CHECK(reload.finish());
            CHECK(reload.copies() == 4);
            for (int index = 0; index < 3; ++index) {
                CHECK(pool.copy_block(index, downloaded.data(), true));
                CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
                CHECK(std::memcmp(downloaded.data(), legacy.blocks[index]->rows.data(), pool.block_bytes()) == 0);
            }
        }
        CHECK(released);
        LayerHostReload fragmented(&pool, image.blocks, {1, 3, 5});
        CHECK(fragmented.finish());
        CHECK(fragmented.copies() == 12);
        for (int index = 0; index < 3; ++index) {
            CHECK(pool.copy_block(1 + 2 * index, downloaded.data(), true));
            CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
            CHECK(std::memcmp(downloaded.data(), legacy.blocks[index]->rows.data(), pool.block_bytes()) == 0);
        }
        LayerHostReload persisted(&pool, restored.blocks, {0, 1, 2});
        CHECK(persisted.finish());
        CHECK(persisted.copies() == 12);
        for (int index = 0; index < 3; ++index) {
            CHECK(pool.copy_block(index, downloaded.data(), true));
            CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
            CHECK(std::memcmp(downloaded.data(), legacy.blocks[index]->rows.data(), pool.block_bytes()) == 0);
        }
        LayerHostReload invalid(&pool, image.blocks, {0, 1, 8});
        CHECK(!invalid.finish());
    });
}
