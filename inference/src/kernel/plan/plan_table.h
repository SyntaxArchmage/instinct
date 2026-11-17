#pragma once

#include "kernel/cuda/linear.h"
#include "kernel/plan.h"

#include <cstdint>

namespace instinct::kernel::plan {
// One measured kernel-plan row. Provenance (what was measured and when) lives
// as a comment beside the row in plan_table.inc; rows are pure data.
struct Row {
    Key key;
    Arm arm;
};

// Linear keys carry the epilogue kind in flags.
constexpr std::int32_t kEpilogueNone =
    static_cast<std::int32_t>(cuda::Epilogue::None);
constexpr std::int32_t kEpilogueResidual =
    static_cast<std::int32_t>(cuda::Epilogue::Residual);
constexpr std::int32_t kEpilogueSiluMul =
    static_cast<std::int32_t>(cuda::Epilogue::SiluMul);
}  // namespace instinct::kernel::plan
