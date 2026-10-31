#pragma once

#include <optional>
#include <stdexcept>

// Internal to src/scheduler: the shared error conventions of the three
// scheduler translation units. Not installed, not part of the module's API.
namespace instinct::scheduler::detail {

inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

// The "refused, and why" shape admission and selection use: nullopt, with the
// message copied into a caller-supplied slot.
inline std::nullopt_t refuse(const char** error, const char* message) {
    if (error != nullptr) *error = message;
    return std::nullopt;
}

}  // namespace instinct::scheduler::detail