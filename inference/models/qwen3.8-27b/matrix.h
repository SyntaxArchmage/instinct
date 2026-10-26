#pragma once

#include <cstdint>

namespace instinct::models::qwen38 {
// A row-major [out, in] matrix with a GGML element type. `data` may point into
// a GGUF mapping or other owned storage; the view never copies payload.
struct MatrixView {
    const void* data = nullptr;
    std::int32_t type = -1;
};
}  // namespace instinct::models::qwen38
