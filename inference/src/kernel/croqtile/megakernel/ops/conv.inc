// op 4 CONV: causal depthwise conv over a ring-buffer window, then SiLU. One thread per (row, channel).
// Window slot for position p is p % taps; the output reads the taps-1 older slots starting at
// (past+1) % taps and the NEW input as the last tap, then the new input overwrites slot past % taps.
// Each (row, channel) only touches its own window column, so there is no cross-thread hazard.
if (op == 4) {
  s64 conv_x = prog.at(pc, 1);
  s64 conv_w = prog.at(pc, 2);
  s64 conv_out = prog.at(pc, 3);
  s64 conv_row0 = prog.at(pc, 4);
  s64 conv_batch = prog.at(pc, 5);
  s64 conv_ch = prog.at(pc, 6);
  s64 conv_taps = prog.at(pc, 7);
  s64 conv_total = conv_batch * conv_ch;
  mutable s64 conv_it = bx * 128 + t;
  while (conv_it < conv_total) {
    s64 conv_r = conv_it / conv_ch;
    s64 conv_c = conv_it % conv_ch;
    s64 conv_win = seqs.at(conv_row0 + conv_r, 2);
    s64 conv_past = seqs.at(conv_row0 + conv_r, 4);
    f32 conv_xv = act.at(conv_x + conv_r * conv_ch + conv_c);
    f32 conv_acc{0.0f};
    mutable s64 conv_j = 0;
    while (conv_j < conv_taps) {
      s64 conv_slot = (conv_past + 1 + conv_j) % conv_taps;
      f32 conv_v = conv_j == conv_taps - 1 ? conv_xv : st.at(conv_win + conv_slot * conv_ch + conv_c);
      conv_acc += wf.at(conv_w / 4 + conv_c * conv_taps + conv_j) * conv_v;
      conv_j = conv_j + 1;
    }
    f32 conv_sig = conv_acc / (1.0f + __exp(-conv_acc));
    act.at(conv_out + conv_r * conv_ch + conv_c) = conv_sig;
    st.at(conv_win + (conv_past % conv_taps) * conv_ch + conv_c) = conv_xv;
    conv_it = conv_it + MK_BLOCKS * 128;
  }
}
