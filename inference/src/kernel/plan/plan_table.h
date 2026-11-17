#pragma once

#include "kernel/cuda/linear.h"
#include "kernel/plan.h"

#include <cstdint>

namespace instinct::kernel::plan {
// One measured kernel-plan row. Provenance (what was measured and when) lives
// as a comment beside the row in plan_table.inc; rows are pure data. `key.s0`
// is the interval's measured lower bound and `s0_hi` its inclusive upper bound
// (equal for exact rows).
struct Row {
    Key key;
    std::int64_t s0_hi = 0;
    Arm arm;
};

// True when `row` covers `key`: exact on every field but s0, which must lie
// inside the row's inclusive seq interval.
constexpr bool row_covers(const Row& row, const Key& key) {
    return row.key.op == key.op && row.key.dtype == key.dtype &&
           key.s0 >= row.key.s0 && key.s0 <= row.s0_hi &&
           row.key.s1 == key.s1 && row.key.s2 == key.s2 &&
           row.key.flags == key.flags;
}

// Linear keys carry the epilogue kind in flags.
constexpr std::int32_t kEpilogueNone =
    static_cast<std::int32_t>(cuda::Epilogue::None);
constexpr std::int32_t kEpilogueResidual =
    static_cast<std::int32_t>(cuda::Epilogue::Residual);
constexpr std::int32_t kEpilogueSiluMul =
    static_cast<std::int32_t>(cuda::Epilogue::SiluMul);
}  // namespace instinct::kernel::plan
