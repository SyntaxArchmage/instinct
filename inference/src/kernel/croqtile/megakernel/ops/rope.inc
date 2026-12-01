// op 6 ROPE: in-place rotary on x (heads heads of width values per row). Rotates the first rot dims
// as pairs (i, i + rot/2) with cos/sin tables [position][rot/2] (F32, weights arena) at position past.
// One thread per (row, head, pair); every pair touches only its own two elements.
if (op == 6) {
  s64 rope_x = prog.at(pc, 1);
  s64 rope_cos = prog.at(pc, 2);
  s64 rope_sin = prog.at(pc, 3);
  s64 rope_row0 = prog.at(pc, 4);
  s64 rope_batch = prog.at(pc, 5);
  s64 rope_heads = prog.at(pc, 6);
  s64 rope_width = prog.at(pc, 7);
  s64 rope_rot = prog.at(pc, 8);
  s64 rope_half = rope_rot / 2;
  s64 rope_pairs = rope_heads * rope_half;
  s64 rope_total = rope_batch * rope_pairs;
  mutable s64 rope_it = bx * 128 + t;
  while (rope_it < rope_total) {
    s64 rope_r = rope_it / rope_pairs;
    s64 rope_rem = rope_it % rope_pairs;
    s64 rope_h = rope_rem / rope_half;
    s64 rope_i = rope_rem % rope_half;
    s64 rope_past = seqs.at(rope_row0 + rope_r, 4);
    s64 rope_tab = rope_past * rope_half + rope_i;
    f32 rope_cv = wf.at(rope_cos / 4 + rope_tab);
    f32 rope_sv = wf.at(rope_sin / 4 + rope_tab);
    s64 rope_base = rope_x + (rope_r * rope_heads + rope_h) * rope_width;
    f32 rope_lo = act.at(rope_base + rope_i);
    f32 rope_hi = act.at(rope_base + rope_i + rope_half);
    act.at(rope_base + rope_i) = rope_lo * rope_cv - rope_hi * rope_sv;
    act.at(rope_base + rope_i + rope_half) = rope_lo * rope_sv + rope_hi * rope_cv;
    rope_it = rope_it + MK_BLOCKS * 128;
  }
}
