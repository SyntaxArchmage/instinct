// op 7 CACHE: append the new K and V rows (act at p1 and p2, row b at b*width) to the per-sequence
// caches at position past: st[k_off + past*width + col]. One thread per (row, column).
if (op == 7) {
  s64 cache_k = prog.at(pc, 1);
  s64 cache_v = prog.at(pc, 2);
  s64 cache_row0 = prog.at(pc, 3);
  s64 cache_batch = prog.at(pc, 4);
  s64 cache_width = prog.at(pc, 5);
  s64 cache_total = cache_batch * cache_width;
  mutable s64 cache_it = bx * 128 + t;
  while (cache_it < cache_total) {
    s64 cache_r = cache_it / cache_width;
    s64 cache_c = cache_it % cache_width;
    s64 cache_past = seqs.at(cache_row0 + cache_r, 4);
    s64 cache_kd = seqs.at(cache_row0 + cache_r, 0) + cache_past * cache_width + cache_c;
    s64 cache_vd = seqs.at(cache_row0 + cache_r, 1) + cache_past * cache_width + cache_c;
    st.at(cache_kd) = act.at(cache_k + cache_r * cache_width + cache_c);
    st.at(cache_vd) = act.at(cache_v + cache_r * cache_width + cache_c);
    cache_it = cache_it + MK_BLOCKS * 128;
  }
}
