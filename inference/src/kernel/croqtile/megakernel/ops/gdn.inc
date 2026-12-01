// op 5 GDN: gated-delta-net single-token recurrence, native semantics of gdn() in
// kernel/cuda/megakernel.cu. One task per (row, value head); tasks are grid-strided over blocks.
// The block stages the task's q and k (key_dim <= 128) in shared memory, then thread t (t < value_dim)
// owns value column t of the [key_dim][value_dim] recurrent state. kS and the delta use the OLD state,
// out uses the UPDATED state and is scaled by 1/sqrt(key_dim). Every thread reaches both barriers.
if (op == 5) {
  s64 qkv_off = prog.at(pc, 1);
  s64 alpha_off = prog.at(pc, 2);
  s64 beta_off = prog.at(pc, 3);
  s64 out_off = prog.at(pc, 4);
  s64 seq_row0 = prog.at(pc, 5);
  s64 batch = prog.at(pc, 6);
  s64 heads = prog.at(pc, 7);
  s64 key_heads = prog.at(pc, 8);
  s64 key_dim = prog.at(pc, 9);
  s64 value_dim = prog.at(pc, 10);
  s64 gdn_qdim = key_heads * key_dim;
  s64 gdn_channels = 2 * gdn_qdim + heads * value_dim;
  f32 gdn_scale = 1.0f / __sqrt(__to<f32>(key_dim));
  shared f32 [128] gdn_q;
  shared f32 [128] gdn_k;
  mutable s64 gdn_task = bx;
  while (gdn_task < batch * heads) {
    s64 gdn_row = gdn_task / heads;
    s64 gdn_head = gdn_task % heads;
    s64 gdn_kh = gdn_head % key_heads;
    s64 gdn_base = qkv_off + gdn_row * gdn_channels;
    s64 gdn_rec = seqs.at(seq_row0 + gdn_row, 3);
    mutable s64 gdn_kk = t;
    while (gdn_kk < key_dim) {
      gdn_q.at(gdn_kk) = act.at(gdn_base + gdn_kh * key_dim + gdn_kk);
      gdn_k.at(gdn_kk) = act.at(gdn_base + gdn_qdim + gdn_kh * key_dim + gdn_kk);
      gdn_kk = gdn_kk + 128;
    }
    sync.barrier : block;
    if (t < value_dim) {
      f32 gdn_decay = __exp(act.at(alpha_off + gdn_row * heads + gdn_head));
      f32 gdn_beta = act.at(beta_off + gdn_row * heads + gdn_head);
      f32 gdn_v = act.at(gdn_base + 2 * gdn_qdim + gdn_head * value_dim + t);
      f32 gdn_ks{0.0f};
      mutable s64 gdn_i = 0;
      while (gdn_i < key_dim) {
        gdn_ks += st.at(gdn_rec + (gdn_head * key_dim + gdn_i) * value_dim + t) * gdn_k.at(gdn_i);
        gdn_i = gdn_i + 1;
      }
      f32 gdn_delta = (gdn_v - gdn_decay * gdn_ks) * gdn_beta;
      f32 gdn_value{0.0f};
      mutable s64 gdn_j = 0;
      while (gdn_j < key_dim) {
        s64 gdn_idx = gdn_rec + (gdn_head * key_dim + gdn_j) * value_dim + t;
        f32 gdn_cell = st.at(gdn_idx) * gdn_decay + gdn_k.at(gdn_j) * gdn_delta;
        st.at(gdn_idx) = gdn_cell;
        gdn_value += gdn_cell * gdn_q.at(gdn_j);
        gdn_j = gdn_j + 1;
      }
      act.at(out_off + (gdn_row * heads + gdn_head) * value_dim + t) = gdn_value * gdn_scale;
    }
    sync.barrier : block;
    gdn_task = gdn_task + MK_BLOCKS;
  }
}
