#pragma once

#include "qwen3.8-27b/block_utils.h"
#include "qwen3.8-27b/error.h"

#include <cstdint>
#include <string>
#include <vector>

namespace instinct::models::qwen38 {
// Shared greedy K=1 speculative step. ModelT provides forward, mtp_decode,
// forward_all_logits, save_state/restore_state, and config(); StateT/SnapshotT
// are its state and checkpoint types. The caller validates its own state once;
// this function owns the accept/replay policy, so host and device cannot drift.
template <typename ModelT, typename StateT, typename SnapshotT>
bool greedy_speculative_step(const ModelT& model, const float* logits, StateT* state,
                             SnapshotT* scratch, float* next_logits,
                             std::int32_t tokens[2], bool* accepted,
                             std::string* error) {
    const int vocab = static_cast<int>(model.config().vocab_size);
    const std::int32_t next = argmax(logits, vocab);
    if (!model.save_state(*state, scratch)) {
        return detail::fail(error, "cannot snapshot state");
    }
    std::vector<float> draft(static_cast<std::size_t>(vocab));
    if (!model.mtp_decode(next, state, draft.data(), error)) return false;
    const std::int32_t drafted = argmax(draft.data(), vocab);

    std::vector<float> verify(static_cast<std::size_t>(2) * vocab);
    const std::int32_t pair[2] = {next, drafted};
    if (!model.forward_all_logits(pair, 2, state, verify.data(), error)) return false;
    const std::int32_t main_first = argmax(verify.data(), vocab);
    tokens[0] = next;
    if (main_first != drafted) {
        // The verification forward consumed the wrong token at position L+1,
        // so rewind and replay the main model's own pair.
        if (!model.restore_state(state, *scratch)) {
            return detail::fail(error, "cannot restore state");
        }
        const std::int32_t replay_pair[2] = {next, main_first};
        tokens[1] = main_first;
        *accepted = false;
        return model.forward(replay_pair, 2, state, next_logits, error);
    }
    tokens[1] = drafted;
    *accepted = true;
    for (int i = 0; i < vocab; ++i) next_logits[i] = verify[vocab + i];
    return true;
}
}  // namespace instinct::models::qwen38
