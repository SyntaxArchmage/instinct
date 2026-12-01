// op 8 ATTN: single-token decode attention over the KV cache, one block task per (row, head).
// The 128 threads run an online softmax in tiles of 16 keys. Warp w scores keys w, w+4, ...;
// lane 0 of each warp reduces the 32 partial dots through shared memory. Thread t owns output dims
// t and t+128 (width up to 256); its accumulators live in at_acc. Shared state: at_ms[0] running max,
// at_ms[1] running denominator, at_ms[2] rescale factor of the current tile.
// Block barriers are reached uniformly: every trip count below depends only on block-uniform values.
if (op == 8) {
  s64 at_q_off = prog.at(pc, 1);
  s64 at_qg_off = prog.at(pc, 2);
  s64 at_out_off = prog.at(pc, 3);
  s64 at_seq0 = prog.at(pc, 4);
  s64 at_batch = prog.at(pc, 5);
  s64 at_heads = prog.at(pc, 6);
  s64 at_kv_heads = prog.at(pc, 7);
  s64 at_width = prog.at(pc, 8);
  s64 at_group = at_heads / at_kv_heads;
  s64 at_total = at_batch * at_heads;
  f32 at_norm = __sqrt(__to<f32>(at_width));
  shared f32 [16] at_sc;
  shared f32 [4] at_ms;
  shared f32 [128] at_red;
  shared f32 [256] at_acc;
  mutable s64 at_task = bx;
  while (at_task < at_total) {
    s64 at_row = at_task / at_heads;
    s64 at_head = at_task % at_heads;
    s64 at_kvh = at_head / at_group;
    s64 at_srow = at_seq0 + at_row;
    s64 at_k_off = seqs.at(at_srow, 0);
    s64 at_v_off = seqs.at(at_srow, 1);
    s64 at_past = seqs.at(at_srow, 4);
    s64 at_head_off = (at_row * at_heads + at_head) * at_width;
    s64 at_q_base = at_q_off + at_head_off;
    s64 at_warp = t / 32;
    s64 at_lane = t % 32;
    if (t == 0) {
      at_ms.at(0) = -3.0e38f;
      at_ms.at(1) = 0.0f;
    }
    at_acc.at(t) = 0.0f;
    at_acc.at(t + 128) = 0.0f;
    sync.barrier : block;
    mutable s64 at_first = 0;
    while (at_first <= at_past) {
      s64 at_rem = at_past + 1 - at_first;
      s64 at_count = at_rem < 16 ? at_rem : 16;
      // Scores of this tile: warp-uniform loop, warp-local reduction.
      mutable s64 at_j = at_warp;
      while (at_j < at_count) {
        s64 at_key = at_first + at_j;
        s64 at_kbase = at_k_off + (at_key * at_kv_heads + at_kvh) * at_width;
        f32 at_part{0.0f};
        mutable s64 at_d = at_lane;
        while (at_d < at_width) {
          at_part += act.at(at_q_base + at_d) * st.at(at_kbase + at_d);
          at_d = at_d + 32;
        }
        at_red.at(t) = at_part;
        sync.barrier : thread;
        if (at_lane == 0) {
          f32 at_dot{0.0f};
          mutable s64 at_l = 0;
          while (at_l < 32) {
            at_dot += at_red.at(at_warp * 32 + at_l);
            at_l = at_l + 1;
          }
          at_sc.at(at_j) = at_dot / at_norm;
        }
        sync.barrier : thread;
        at_j = at_j + 4;
      }
      sync.barrier : block;
      // Online softmax bookkeeping, done by thread 0 for the whole block.
      if (t == 0) {
        f32 at_old_m = at_ms.at(0);
        f32 at_tmax = at_old_m;
        mutable s64 at_c = 0;
        while (at_c < at_count) {
          at_tmax = __max(at_tmax, at_sc.at(at_c));
          at_c = at_c + 1;
        }
        f32 at_r = __exp(at_old_m - at_tmax);
        f32 at_sum{0.0f};
        at_c = 0;
        while (at_c < at_count) {
          f32 at_p = __exp(at_sc.at(at_c) - at_tmax);
          at_sc.at(at_c) = at_p;
          at_sum += at_p;
          at_c = at_c + 1;
        }
        at_ms.at(0) = at_tmax;
        at_ms.at(1) = at_ms.at(1) * at_r + at_sum;
        at_ms.at(2) = at_r;
      }
      sync.barrier : block;
      // Accumulate V of this tile into the per-thread output slots.
      f32 at_r2 = at_ms.at(2);
      f32 at_v0{0.0f};
      f32 at_v1{0.0f};
      mutable s64 at_c2 = 0;
      while (at_c2 < at_count) {
        s64 at_vkey = at_first + at_c2;
        f32 at_pw = at_sc.at(at_c2);
        s64 at_vb = at_v_off + (at_vkey * at_kv_heads + at_kvh) * at_width;
        if (t < at_width) { at_v0 += at_pw * st.at(at_vb + t); }
        if (t + 128 < at_width) { at_v1 += at_pw * st.at(at_vb + t + 128); }
        at_c2 = at_c2 + 1;
      }
      if (t < at_width) { at_acc.at(t) = at_acc.at(t) * at_r2 + at_v0; }
      if (t + 128 < at_width) { at_acc.at(t + 128) = at_acc.at(t + 128) * at_r2 + at_v1; }
      sync.barrier : block;
      at_first = at_first + 16;
    }
    // Output: (acc / denominator) * sigmoid(gate). Gate for (row, head) sits at 2*offset + width + d.
    f32 at_den = at_ms.at(1);
    if (t < at_width) {
      f32 at_g = act.at(at_qg_off + 2 * at_head_off + at_width + t);
      act.at(at_out_off + at_head_off + t) = (at_acc.at(t) / at_den) * (1.0f / (1.0f + __exp(-at_g)));
    }
    if (t + 128 < at_width) {
      f32 at_g1 = act.at(at_qg_off + 2 * at_head_off + at_width + t + 128);
      act.at(at_out_off + at_head_off + t + 128) = (at_acc.at(t + 128) / at_den) * (1.0f / (1.0f + __exp(-at_g1)));
    }
    sync.barrier : block;
    at_task = at_task + MK_BLOCKS;
  }
}
