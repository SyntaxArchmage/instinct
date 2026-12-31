// Measured kernel-plan rows. One line per concrete workload where a
// non-default arm won: PLAN_ROW(op, dtype, s0_lo, s0_hi, s1, s2, flags, arm).
// Every row except the 1024x5120 attention k/v pair (whose fused dp4a pair is
// faster than two split8 arm calls at seq 128) carries the measured seq
// interval [16,128] from var/perf/probe_croq_seq: the pipelined f16-partials
// split-K arms have a shape-independent floor (~0.04-0.10 ms) below the seq=16
// dp4a times, while the seq=8 defaults still win, so partial prefill chunks
// share the arm per shape and prefix-cache legs stay consistent (mixing arms
// between a cached prefix and its recompute broke server-64 score_prefix_hit).
// Add a row only when the arm beat Default by >= 5% on the measured shape and
// passed parity; test_kernel_plan re-times every row at both interval endpoints
// and fails if the arm is no longer the fastest. See
// docs/design/21-kernel-dispatch.md.

// 17408x5120 MLP gate (64 layers); 272 CTAs, 2-way split-K with the
// three-block bound and f16 partials; 0.098 ms vs dp4a 0.739 ms (7.6x) at seq
// 128. Measured interval [16,128] (probe_croq_seq: arm 0.098 ms; dp4a
// 0.739/0.203/0.109 ms at seq 128/32/16, ~0.06 ms at seq 8).
PLAN_ROW(Op::Linear, kTypeQ4_0, 16, 128, 17408, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 17408x5120 MLP up (64 layers), SiluMul in the combine epilogue; 272 CTAs,
// 2-way split-K with the three-block bound and f16 partials; 0.190 ms vs
// dp4a 0.747 ms (3.93x), rel 5.7e-4 at seq 128. Measured interval [16,128]
// (probe_croq_seq: same shape/delta as the gate row, arm ~0.098 ms; dp4a
// 0.739/0.203/0.109 ms at seq 128/32/16, ~0.06 ms at seq 8).
PLAN_ROW(Op::Linear, kTypeQ4_0, 16, 128, 17408, 5120, kEpilogueSiluMul,
         Arm::CroqTileQ4Wgmma)
// 17408x5120 ffn_down (64 layers); 80 CTAs, 4-way split-K with f16
// partials; 0.178 ms vs dp4a 0.773 ms (4.34x), rel 3.1e-4 at seq 128.
// Measured interval [16,128] (probe_croq_seq: pipelined f16 partials 0.092 ms;
// dp4a 0.737/0.212/0.123 ms at seq 128/32/16, 0.076 ms at seq 8).
PLAN_ROW(Op::Linear, kTypeQ4_0, 16, 128, 5120, 17408, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)
// 12288x5120 attention wq (16 layers); 0.073 ms vs dp4a 0.526 ms (7.2x),
// rel 3.7e-5 at seq 128. Measured interval [16,128] (probe_croq_seq: arm
// 0.073 ms; dp4a 0.526/0.147/0.080 ms at seq 128/32/16, below the arm floor at
// seq 8).
PLAN_ROW(Op::Linear, kTypeQ4_0, 16, 128, 12288, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 10240x5120 GDN wqkv (48 layers); 160 CTAs, 2-way split-K with the
// three-block bound and f16 partials; 0.061 ms vs dp4a 0.442 ms (7.3x),
// rel 5.7e-4 at seq 128. Measured interval [16,128] (probe_croq_seq: arm
// 0.061 ms; dp4a 0.442/0.127/0.068 ms at seq 128/32/16, 0.035 ms at seq 8).
PLAN_ROW(Op::Linear, kTypeQ4_0, 16, 128, 10240, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 6144x5120 GDN z (48 layers); 96 CTAs, 2-way split-K with f16 partials;
// 0.045 ms vs dp4a 0.267 ms (6.0x), rel 5.7e-4 at seq 128. Measured interval
// [16,128] (probe_croq_seq: arm 0.045 ms; dp4a 0.267/0.077/0.048 ms at seq
// 128/32/16, 0.028 ms at seq 8).
PLAN_ROW(Op::Linear, kTypeQ4_0, 16, 128, 6144, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 5120x6144 attention wo (16 layers); 80 CTAs, 4-way split-K with f16
// partials; 0.076 ms vs dp4a 0.260 ms (3.42x), rel 7.9e-4 at seq 128.
// Measured interval [16,128] (probe_croq_seq: pipelined f16 partials 0.040 ms;
// dp4a 0.271/0.079/0.047 ms at seq 128/32/16, 0.034 ms at seq 8).
PLAN_ROW(Op::Linear, kTypeQ4_0, 16, 128, 5120, 6144, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)
// 1024x5120 attention k/v pair (16 layers), one arm call per side; the
// 16-block launch uses the pipelined 8-way split with f16 partials: single
// 0.034 ms vs dp4a 0.056 ms (1.64x), prepared pair 0.060 ms vs the fused
// dp4a 0.091 ms (1.53x), rel 4.3e-4; exact seq 128.
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 128, 1024, 5120, kEpilogueNone,
         Arm::CroqTileQ4Wgmma)
// 5120x6144 GDN ssm_out (48 layers); Q5_K staged to f16 then the 4-way split
// f16 GEMM with f16 partials: 0.114 ms vs dp4a 0.519 ms (4.57x), rel 9.9e-4
// at seq 128 (the dp4a arm quantizes the staged weights to int8, so parity is
// not tighter). Measured interval [16,128] (probe_croq_seq: pipelined f16
// partials 0.064 ms; dp4a 0.508/0.141/0.080 ms at seq 128/32/16, 0.049 ms at
// seq 8).
PLAN_ROW(Op::Linear, kTypeQ5_K, 16, 128, 5120, 6144, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)
// 5120x17408 ffn_down on the 8 Q4_1 blocks; in-fragment d*q + m, 4-way
// split-K with f16 partials: 0.194 ms vs dp4a 1.177 ms (6.07x), rel 2.4e-4 at
// seq 128. Measured interval [16,128] (probe_croq_seq: pipelined f16 partials
// 0.092 ms; dp4a 0.936/0.260/0.190 ms at seq 128/32/16, 0.105 ms at seq 8).
PLAN_ROW(Op::Linear, kTypeQ4_1, 16, 128, 5120, 17408, kEpilogueResidual,
         Arm::CroqTileQ4Wgmma)

// Qwen3.5-9B Q4_0 prefill rows on the sm_86 mma.sync.m16n8k32 arm (32-row x
// 32-token warp tile, per-32-block scales folded in registers, block-level
// 16-unit K-chunk weight tile shared by both warps across 64 tokens with
// cp.async, one-unit-ahead activation prefetch). Exact seq 128 (the deployed
// prefill chunk) only: the arm measured faster there at every listed shape
// while losing at seq 16 and on the narrow 1024-row wk/wv pair, which stays
// Default. Measured with the same 100-rep harness as test_kernel_plan on the
// RTX 3070: gate 3.36x, up 2.90x, down 2.90x, wq/wqkv 3.27x, wo 2.64x,
// z 2.90x.
// 12288x4096 MLP gate (32 layers).
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 128, 12288, 4096, kEpilogueNone,
         Arm::MmaSyncQ4Sm86)
// 12288x4096 MLP up (32 layers), SiluMul epilogue.
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 128, 12288, 4096, kEpilogueSiluMul,
         Arm::MmaSyncQ4Sm86)
// 4096x12288 MLP down (32 Q4_0 layers), Residual epilogue.
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 128, 4096, 12288, kEpilogueResidual,
         Arm::MmaSyncQ4Sm86)
// 8192x4096 attention wq (8 layers) and GDN wqkv (24 layers).
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 128, 8192, 4096, kEpilogueNone,
         Arm::MmaSyncQ4Sm86)
// 4096x4096 attention wo (8 layers), Residual epilogue.
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 128, 4096, 4096, kEpilogueResidual,
         Arm::MmaSyncQ4Sm86)
// 4096x4096 GDN z (24 layers).
PLAN_ROW(Op::Linear, kTypeQ4_0, 128, 128, 4096, 4096, kEpilogueNone,
         Arm::MmaSyncQ4Sm86)
