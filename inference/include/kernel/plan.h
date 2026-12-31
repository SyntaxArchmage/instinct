#pragma once

#include <cstdint>

namespace instinct::kernel::plan {
// Per-workload kernel selection: a static table maps (op, dtype, shape) to the
// implementation that measured fastest on that concrete workload. Rows cover a
// seq interval: the arm's cost is flat up to its 128-token tile while the
// default's grows, so a row measured at one seq is valid up to the tile. A
// table miss means the op's hand-written CUDA arm. See
// docs/design/21-kernel-dispatch.md.

enum class Op : std::uint8_t {
    Linear = 0,
};

// Implementation arms. Default is the op's hand-written CUDA path; every other
// arm is registered only for keys where it measured faster and passed parity.
enum class Arm : std::uint8_t {
    Default = 0,
    CroqTileQ4Wgmma = 1,
    // Hand-written Q4_0 prefill tile on the int8 tensor pipe
    // (mma.sync.m16n8k32), sm_86 full-rate path; design 22 section 6.
    MmaSyncQ4Sm86 = 2,
    Count = 3,
};

// Op-specific shape fields, in a fixed order per op. For Linear:
//   s0 = seq, s1 = out_dim, s2 = in_dim, flags = epilogue kind.
struct Key {
    Op op;
    std::int32_t dtype;
    std::int64_t s0;
    std::int64_t s1;
    std::int64_t s2;
    std::int32_t flags;
};

constexpr bool operator==(const Key& a, const Key& b) {
    return a.op == b.op && a.dtype == b.dtype && a.s0 == b.s0 && a.s1 == b.s1 &&
           a.s2 == b.s2 && a.flags == b.flags;
}

// Returns the arm whose row covers this key (exact on every field but s0,
// which must lie inside the row's inclusive seq interval), or Arm::Default.
Arm lookup(const Key& key);

// Testing/bench only: forces every lookup to return `arm` (including
// Arm::Default, so a registered row can be compared against the default arm);
// clear_forced_arm() restores the table. Production paths never call these.
void set_forced_arm(Arm arm);
void clear_forced_arm();

// Per-arm invocation counters, for logs and the readout.
void note(Arm arm);
std::uint64_t invocations(Arm arm);

const char* arm_name(Arm arm);
}  // namespace instinct::kernel::plan
