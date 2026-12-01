// op 1 NORM. One block per row (rows loop uniform per block), 128-thread shared tree reduction
// of x*x. kind 0 Rms, 1 L2 (no width division), 2 RmsSilu (multiplies by silu(gate)).
// Native: groups/x_stride/out_stride address row = batch_index*groups + group_index.
if (op == 1) {
  s64 n_x = prog.at(pc, 1);
  s64 n_w = prog.at(pc, 2);
  s64 n_gate = prog.at(pc, 3);
  s64 n_out = prog.at(pc, 4);
  s64 n_rows = prog.at(pc, 5);
  s64 n_width = prog.at(pc, 6);
  s64 n_xs = prog.at(pc, 7);
  s64 n_os = prog.at(pc, 8);
  f32 n_eps = __to<f32>(prog.at(pc, 9)) * 1.0e-12f;
  s64 n_kind = prog.at(pc, 10);
  s64 n_groups0 = prog.at(pc, 11);
  s64 n_xb = prog.at(pc, 12);
  s64 n_ob = prog.at(pc, 13);
  s64 n_groups = n_groups0 > 0 ? n_groups0 : n_rows;
  shared f32 [128] n_red;
  mutable s64 n_row = bx;
  while (n_row < n_rows) {
    s64 n_in = (n_row / n_groups) * n_xb + (n_row % n_groups) * n_xs;
    s64 n_ot = (n_row / n_groups) * n_ob + (n_row % n_groups) * n_os;
    f32 n_sum{0.0f};
    mutable s64 n_d = t;
    while (n_d < n_width) {
      f32 n_v = act.at(n_x + n_in + n_d);
      n_sum += n_v * n_v;
      n_d = n_d + 128;
    }
    n_red.at(t) = n_sum;
    sync.barrier : block;
    if (t < 64) { n_red.at(t) = n_red.at(t) + n_red.at(t + 64); }
    sync.barrier : block;
    if (t < 32) { n_red.at(t) = n_red.at(t) + n_red.at(t + 32); }
    sync.barrier : block;
    if (t < 16) { n_red.at(t) = n_red.at(t) + n_red.at(t + 16); }
    sync.barrier : block;
    if (t < 8) { n_red.at(t) = n_red.at(t) + n_red.at(t + 8); }
    sync.barrier : block;
    if (t < 4) { n_red.at(t) = n_red.at(t) + n_red.at(t + 4); }
    sync.barrier : block;
    if (t < 2) { n_red.at(t) = n_red.at(t) + n_red.at(t + 2); }
    sync.barrier : block;
    if (t < 1) { n_red.at(t) = n_red.at(t) + n_red.at(t + 1); }
    sync.barrier : block;
    f32 n_total = n_red.at(0);
    f32 n_mean = n_kind == 1 ? n_total : n_total / __to<f32>(n_width);
    f32 n_inv = __rsqrt(n_mean + n_eps);
    mutable s64 n_e = t;
    while (n_e < n_width) {
      f32 n_y = act.at(n_x + n_in + n_e) * n_inv;
      if (n_w >= 0) { n_y = n_y * wf.at(n_w / 4 + n_e); }
      if (n_kind == 2) {
        f32 n_g = act.at(n_gate + n_row * n_width + n_e);
        n_y = n_y * (n_g / (1.0f + __exp(-n_g)));
      }
      act.at(n_out + n_ot + n_e) = n_y;
      n_e = n_e + 128;
    }
    // The next row reuses n_red: keep this row's reads ahead of its writes.
    sync.barrier : block;
    n_row = n_row + MK_BLOCKS;
  }
}
