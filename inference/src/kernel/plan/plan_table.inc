// Measured kernel-plan rows. One line per concrete workload where a
// non-default arm won: PLAN_ROW(op, dtype, s0, s1, s2, flags, arm). The comment
// above each row records the measurement it came from. Add a row only when the
// arm beat Default by >= 5% on that exact shape and passed parity;
// test_kernel_plan re-times every row and fails if the selected arm is no
// longer the fastest. See docs/design/21-kernel-dispatch.md.

// 2026-11-18: 0.260 ms vs dp4a 0.740 ms (2.85x), rel 3.7e-5.
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 17408, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 0.267 ms vs dp4a 0.747 ms (2.79x), SiluMul in the transpose.
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 17408, 5120, kEpilogueSiluMul,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 0.586 ms vs dp4a 0.772 ms (1.32x); 80 CTAs, split-K is next.
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 5120, 17408, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)
