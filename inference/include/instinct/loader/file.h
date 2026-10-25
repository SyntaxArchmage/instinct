#pragma once

#include "instinct/loader/gguf.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace instinct::loader {
// Read-only memory mapping of a model file. Tensor bytes never enter the heap.
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept;
    MappedFile& operator=(MappedFile&& other) noexcept;

    const std::uint8_t* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
};

struct TensorView {
    const std::uint8_t* data = nullptr;
    std::size_t bytes = 0;
};

// View of a tensor inside the mapping. nullopt when the type layout is unknown
// or the tensor does not fit the file.
std::optional<TensorView> tensor_data(const GgufModel& model, const GgufTensor& tensor,
                                      const MappedFile& file);
}  // namespace instinct::loader
