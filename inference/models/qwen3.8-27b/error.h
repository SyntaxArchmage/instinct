#pragma once

#include <optional>
#include <string>
#include <utility>

namespace instinct::models::qwen38::detail {
// Shared error sink for config/weight/model helpers. `reject` returns
// std::nullopt so callers can `return reject(error, "...")` from any optional.
inline bool fail(std::string* error, std::string message) {
    if (error != nullptr) *error = std::move(message);
    return false;
}

inline std::nullopt_t reject(std::string* error, std::string message) {
    fail(error, std::move(message));
    return std::nullopt;
}
}  // namespace instinct::models::qwen38::detail
