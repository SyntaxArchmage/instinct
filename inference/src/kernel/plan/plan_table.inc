// Measured kernel-plan rows. One line per concrete workload where a
// non-default arm won: PLAN_ROW(op, dtype, s0_lo, s0_hi, s1, s2, flags, arm).
// s0_lo is the measured seq crossover and s0_hi the 128-token tile ceiling; the
// arm's cost is flat in seq up to its tile while the default's grows, so the
// row covers the whole interval. Add a row only when the arm beat Default by
// >= 5% at both ends of that interval and passed parity; test_kernel_plan
// re-times both ends and fails if the arm is no longer the fastest. See
// docs/design/21-kernel-dispatch.md.

// 2026-11-18: 0.260 ms vs dp4a 0.740 ms (2.85x), rel 3.7e-5; seq 60-128
// (first measured win at 60: 1.21x, 3 reps).
PLAN_ROW(Op::Linear, kTypeQ4_0, 60, 128, 17408, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 0.267 ms vs dp4a 0.747 ms (2.79x), SiluMul in the transpose;
// seq 60-128 (1.21x at 60).
PLAN_ROW(Op::Linear, kTypeQ4_0, 60, 128, 17408, 5120, kEpilogueSiluMul,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 0.376 ms vs dp4a 0.775 ms (2.06x); 80 CTAs, 2-way split-K,
// rel 8.0e-5; seq 60-128 (1.26x at 60, 1.08x at the 64-token tile).
PLAN_ROW(Op::Linear, kTypeQ4_0, 60, 128, 5120, 17408, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 12288x5120 full-attention wq (16 layers); 0.207 ms vs dp4a
// 0.505 ms (2.44x), rel 3.7e-5; seq 60-128 (1.12x at 60).
PLAN_ROW(Op::Linear, kTypeQ4_0, 60, 128, 12288, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 10240x5120 GDN wqkv (48 layers); 0.205 ms vs dp4a 0.421 ms
// (2.05x), rel 3.7e-5; seq 76-128 (1.22x at 76).
PLAN_ROW(Op::Linear, kTypeQ4_0, 76, 128, 10240, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 6144x5120 GDN z (48 layers); 96 CTAs, 4-way split-K: 0.132 ms
// vs dp4a 0.254 ms (1.92x), rel 3.7e-5; seq 68-128 (1.22x at 68).
PLAN_ROW(Op::Linear, kTypeQ4_0, 68, 128, 6144, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 5120x6144 attention output projection (16 layers); 80 CTAs,
// 4-way split-K: 0.110 ms vs dp4a 0.258 ms (2.35x), rel 4.4e-5; seq 56-128
// (1.12x at 56).
PLAN_ROW(Op::Linear, kTypeQ4_0, 56, 128, 5120, 6144, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 1024x5120 attention k/v pair (16 layers), one arm call per side;
// the 16-block launch uses the 8-way split: single 0.045 ms vs dp4a 0.055 ms
// (1.23x), rel 3.7e-5; the deployed pair 0.082 ms vs the fused dp4a 0.090 ms
// (1.10x). Seq 113-128: the fused pair is fast at the 8-token tile boundary
// (112 loses), while odd/2/4-mod-8 widths pay its narrow-tile launches.
PLAN_ROW(Op::Linear, kTypeQ4_0, 113, 128, 1024, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 5120x6144 GDN ssm_out (48 layers); Q5_K staged to f16 then the
// 4-way split f16 GEMM: 0.228 ms vs dp4a 0.512 ms (2.25x), rel 9.6e-4 (the
// dp4a arm quantizes the staged weights to int8, so parity is not tighter);
// seq 64-128 (1.16x at 64).
PLAN_ROW(Op::Linear, kTypeQ5_K, 64, 128, 5120, 6144, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)
// 2026-11-18: 5120x17408 ffn_down on the 8 Q4_1 blocks; in-fragment d*q + m,
// 2-way split-K: 0.372 ms vs dp4a 1.178 ms (3.16x), rel 3.4e-5; seq 56-128
// (1.37x at 56; the measured 5% crossing is 40, but the prefix-cache suite's
// 48-token store leg must not take a different arm from its 32-token adopt leg).
PLAN_ROW(Op::Linear, kTypeQ4_1, 56, 128, 5120, 17408, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)
