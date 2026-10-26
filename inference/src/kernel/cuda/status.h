#pragma once

namespace instinct::kernel::cuda {
enum class Status {
    Ok,
    Unsupported,  // op/type has no CUDA implementation; caller may fall back to CPU
    Error,
};

inline Status to_status(bool ok) { return ok ? Status::Ok : Status::Error; }
}  // namespace instinct::kernel::cuda
