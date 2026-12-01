// op 2 QUANT. One warp per 32-value block (grid-stride over blocks). Block max is zero-seeded and
// NaN-ignoring (a NaN never wins the comparison), scale = max/127, inv = scale>0 ? 1/scale : 0.
// q = round_half_even(x*inv) via the 1.5*2^23 magic constant, stored in NATURAL element order.
if (op == 2) {
  s64 q_x = prog.at(pc, 1);
  s64 q_out = prog.at(pc, 2);
  s64 q_scales = prog.at(pc, 3);
  s64 q_elements = prog.at(pc, 4);
  s64 q_blocks = q_elements / 32;
  s64 q_lane = t % 32;
  shared f32 [128] q_red;
  mutable s64 q_blk = bx * 4 + t / 32;
  while (q_blk < q_blocks) {
    f32 q_v = act.at(q_x + q_blk * 32 + q_lane);
    f32 q_a = __fabs(q_v);
    f32 q_m{0.0f};
    q_m = q_a > q_m ? q_a : q_m;
    q_red.at(t) = q_m;
    sync.barrier : thread;
    if (q_lane < 16) { f32 q_o = q_red.at(t + 16); q_red.at(t) = q_o > q_red.at(t) ? q_o : q_red.at(t); }
    sync.barrier : thread;
    if (q_lane < 8) { f32 q_o = q_red.at(t + 8); q_red.at(t) = q_o > q_red.at(t) ? q_o : q_red.at(t); }
    sync.barrier : thread;
    if (q_lane < 4) { f32 q_o = q_red.at(t + 4); q_red.at(t) = q_o > q_red.at(t) ? q_o : q_red.at(t); }
    sync.barrier : thread;
    if (q_lane < 2) { f32 q_o = q_red.at(t + 2); q_red.at(t) = q_o > q_red.at(t) ? q_o : q_red.at(t); }
    sync.barrier : thread;
    if (q_lane < 1) { f32 q_o = q_red.at(t + 1); q_red.at(t) = q_o > q_red.at(t) ? q_o : q_red.at(t); }
    sync.barrier : thread;
    f32 q_max = q_red.at(t - q_lane);
    f32 q_scale = q_max / 127.0f;
    f32 q_inv = q_scale > 0.0f ? 1.0f / q_scale : 0.0f;
    f32 q_p = q_v * q_inv;
    f32 q_r = (q_p + 12582912.0f) - 12582912.0f;
    if (q_lane == 0) { act.at(q_scales + q_blk) = q_scale; }
    q8.at(q_out + q_blk * 32 + q_lane) = __to<s8>(__to<s32>(q_r));
    sync.barrier : thread;
    q_blk = q_blk + MK_BLOCKS * 4;
  }
}
