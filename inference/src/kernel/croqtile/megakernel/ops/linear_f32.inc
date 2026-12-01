// type 0 F32 weights, f32 activations: lane takes elements lane, lane+32, ...
mutable s64 k = lane;
while (k < in_dim) {
  partial += wf.at(w_row / 4 + k) * act.at(x_off + k);
  k = k + 32;
}
