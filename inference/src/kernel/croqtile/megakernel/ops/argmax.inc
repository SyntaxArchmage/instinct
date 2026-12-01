// op 9 ARGMAX. One block per row. Ties go to the lowest index; a row with any non-finite logit
// writes -1. Values and indices are reduced through shared memory with the same comparator.
if (op == 9) {
  s64 a_x = prog.at(pc, 1);
  s64 a_ids = prog.at(pc, 2);
  s64 a_batch = prog.at(pc, 3);
  s64 a_width = prog.at(pc, 4);
  shared f32 [128] a_val;
  shared s32 [128] a_idx;
  shared s32 [128] a_bad;
  mutable s64 a_row = bx;
  while (a_row < a_batch) {
    f32 a_best{-3.4028234663852886e38f};
    s32 a_bi = 2147483647;
    s32 a_nb = 0;
    mutable s64 a_i = t;
    while (a_i < a_width) {
      f32 a_v = act.at(a_x + a_row * a_width + a_i);
      if (!(__fabs(a_v) <= 3.4028234663852886e38f)) { a_nb = 1; }
      if (a_v > a_best || (a_v == a_best && __to<s32>(a_i) < a_bi)) {
        a_best = a_v;
        a_bi = __to<s32>(a_i);
      }
      a_i = a_i + 128;
    }
    a_val.at(t) = a_best;
    a_idx.at(t) = a_bi;
    a_bad.at(t) = a_nb;
    sync.barrier : block;
    if (t < 64) {
      f32 a_ov = a_val.at(t + 64);
      s32 a_oi = a_idx.at(t + 64);
      if (a_ov > a_val.at(t) || (a_ov == a_val.at(t) && a_oi < a_idx.at(t))) {
        a_val.at(t) = a_ov;
        a_idx.at(t) = a_oi;
      }
      a_bad.at(t) = a_bad.at(t) | a_bad.at(t + 64);
    }
    sync.barrier : block;
    if (t < 32) {
      f32 a_ov = a_val.at(t + 32);
      s32 a_oi = a_idx.at(t + 32);
      if (a_ov > a_val.at(t) || (a_ov == a_val.at(t) && a_oi < a_idx.at(t))) {
        a_val.at(t) = a_ov;
        a_idx.at(t) = a_oi;
      }
      a_bad.at(t) = a_bad.at(t) | a_bad.at(t + 32);
    }
    sync.barrier : block;
    if (t < 16) {
      f32 a_ov = a_val.at(t + 16);
      s32 a_oi = a_idx.at(t + 16);
      if (a_ov > a_val.at(t) || (a_ov == a_val.at(t) && a_oi < a_idx.at(t))) {
        a_val.at(t) = a_ov;
        a_idx.at(t) = a_oi;
      }
      a_bad.at(t) = a_bad.at(t) | a_bad.at(t + 16);
    }
    sync.barrier : block;
    if (t < 8) {
      f32 a_ov = a_val.at(t + 8);
      s32 a_oi = a_idx.at(t + 8);
      if (a_ov > a_val.at(t) || (a_ov == a_val.at(t) && a_oi < a_idx.at(t))) {
        a_val.at(t) = a_ov;
        a_idx.at(t) = a_oi;
      }
      a_bad.at(t) = a_bad.at(t) | a_bad.at(t + 8);
    }
    sync.barrier : block;
    if (t < 4) {
      f32 a_ov = a_val.at(t + 4);
      s32 a_oi = a_idx.at(t + 4);
      if (a_ov > a_val.at(t) || (a_ov == a_val.at(t) && a_oi < a_idx.at(t))) {
        a_val.at(t) = a_ov;
        a_idx.at(t) = a_oi;
      }
      a_bad.at(t) = a_bad.at(t) | a_bad.at(t + 4);
    }
    sync.barrier : block;
    if (t < 2) {
      f32 a_ov = a_val.at(t + 2);
      s32 a_oi = a_idx.at(t + 2);
      if (a_ov > a_val.at(t) || (a_ov == a_val.at(t) && a_oi < a_idx.at(t))) {
        a_val.at(t) = a_ov;
        a_idx.at(t) = a_oi;
      }
      a_bad.at(t) = a_bad.at(t) | a_bad.at(t + 2);
    }
    sync.barrier : block;
    if (t < 1) {
      f32 a_ov = a_val.at(t + 1);
      s32 a_oi = a_idx.at(t + 1);
      if (a_ov > a_val.at(t) || (a_ov == a_val.at(t) && a_oi < a_idx.at(t))) {
        a_val.at(t) = a_ov;
        a_idx.at(t) = a_oi;
      }
      a_bad.at(t) = a_bad.at(t) | a_bad.at(t + 1);
    }
    sync.barrier : block;
    if (t == 0) {
      if (a_bad.at(0) != 0) { tok.at(a_ids + a_row) = -1; }
      if (a_bad.at(0) == 0) { tok.at(a_ids + a_row) = a_idx.at(0); }
    }
    sync.barrier : block;
    a_row = a_row + MK_BLOCKS;
  }
}
