#include "kernel/plan.h"

#include "kernel/quant.h"
#include "plan_table.h"

#include <atomic>

namespace instinct::kernel::plan {
namespace {
constexpr Row kRows[] = {
#define PLAN_ROW(op, dtype, s0, s0_hi, s1, s2, flags, arm) \
    Row{{op, dtype, s0, s1, s2, flags}, s0_hi, arm},
#include "plan_table.inc"
#undef PLAN_ROW
};
constexpr int kRowCount = static_cast<int>(sizeof(kRows) / sizeof(kRows[0]));

// Rows stay in the table in every build; an arm that is not linked in this
// build is unavailable, so the lookup falls back to Default.
constexpr bool arm_available(Arm arm) {
    if (arm == Arm::Default || arm == Arm::MmaSyncQ4Sm86) return true;
#if defined(INSTINCT_WITH_CROQTILE)
    if (arm == Arm::CroqTileQ4Wgmma) return true;
#endif
    return false;
}

constexpr bool valid_arm(Arm arm) { return arm < Arm::Count; }

// Arm::Count means "no override": every valid arm can be forced, including
// Default, so the benchmark can compare a registered row against it.
std::atomic<Arm> forced_arm{Arm::Count};
std::atomic<std::uint64_t> counts[static_cast<int>(Arm::Count)];
}  // namespace

Arm lookup(const Key& key) {
    const Arm forced = forced_arm.load(std::memory_order_relaxed);
    if (forced != Arm::Count) return forced;
    for (int i = 0; i < kRowCount; ++i) {
        if (row_covers(kRows[i], key) && arm_available(kRows[i].arm)) {
            return kRows[i].arm;
        }
    }
    return Arm::Default;
}

void set_forced_arm(Arm arm) { forced_arm.store(arm, std::memory_order_relaxed); }

void clear_forced_arm() {
    forced_arm.store(Arm::Count, std::memory_order_relaxed);
}

void note(Arm arm) {
    if (valid_arm(arm)) {
        counts[static_cast<int>(arm)].fetch_add(1, std::memory_order_relaxed);
    }
}

std::uint64_t invocations(Arm arm) {
    if (!valid_arm(arm)) return 0;
    return counts[static_cast<int>(arm)].load(std::memory_order_relaxed);
}

const char* arm_name(Arm arm) {
    switch (arm) {
        case Arm::Default:
            return "cuda-default";
        case Arm::CroqTileQ4Wgmma:
            return "croqtile-q4-wgmma";
        case Arm::MmaSyncQ4Sm86:
            return "mma-sync-q4-sm86";
        case Arm::Count:
            break;
    }
    return "unknown";
}
}  // namespace instinct::kernel::plan
