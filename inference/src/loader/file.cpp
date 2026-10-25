#include "instinct/loader/file.h"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

namespace instinct::loader {
MappedFile::MappedFile(const std::filesystem::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("cannot open " + path.string() + ": " + std::strerror(errno));
    }
    struct stat info {};
    if (::fstat(fd, &info) != 0 || info.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("cannot stat or empty file: " + path.string());
    }
    void* mapped = ::mmap(nullptr, static_cast<std::size_t>(info.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        throw std::runtime_error("mmap failed for " + path.string() + ": " + std::strerror(errno));
    }
    data_ = static_cast<const std::uint8_t*>(mapped);
    size_ = static_cast<std::size_t>(info.st_size);
}

MappedFile::~MappedFile() {
    if (data_ != nullptr) ::munmap(const_cast<std::uint8_t*>(data_), size_);
}

MappedFile::MappedFile(MappedFile&& other) noexcept : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        if (data_ != nullptr) ::munmap(const_cast<std::uint8_t*>(data_), size_);
        data_ = other.data_;
        size_ = other.size_;
        other.data_ = nullptr;
        other.size_ = 0;
    }
    return *this;
}

std::optional<TensorView> tensor_data(const GgufModel& model, const GgufTensor& tensor,
                                      const MappedFile& file) {
    const auto bytes = tensor_byte_size(tensor);
    if (!bytes || model.data_offset > file.size()) return std::nullopt;
    const std::uint64_t available = file.size() - model.data_offset;
    if (tensor.offset > available || *bytes > available - tensor.offset) return std::nullopt;
    return TensorView{file.data() + model.data_offset + tensor.offset,
                      static_cast<std::size_t>(*bytes)};
}
}  // namespace instinct::loader
