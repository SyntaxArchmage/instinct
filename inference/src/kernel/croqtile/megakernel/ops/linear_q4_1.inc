// type 2 Q4_1 weights, int8 activation plane: lane takes units lane, lane+32, ...
// w = d*q + m with q the unsigned nibble 0..15. Per unit: d*xs*sum(q*a) + m*xs*sum(a),
// the same split as the native dp4a kDp4aMin path. Nibble i (i<16) pairs with activation i,
// nibble i (high half) pairs with activation 16+i, as in the Q4_0 fragment.
mutable s64 u = lane;
while (u < units32) {
  s64 boff = w_row + u * 20;
  f32 d = __to<f32>(wh.at(boff / 2));
  f32 m = __to<f32>(wh.at(boff / 2 + 1));
  f32 xscale = act.at(xs_off + u);
  mutable s32 isum = 0;
  mutable s32 asum = 0;
  foreach i in [16] {
    s32 byte = __to<s32>(wb.at(boff + 4 + i));
    s32 lo = byte & 15;
    s32 hi = byte >> 4;
    s32 alo = __to<s32>(q8.at(x_off + u * 32 + i));
    s32 ahi = __to<s32>(q8.at(x_off + u * 32 + 16 + i));
    isum = isum + lo * alo + hi * ahi;
    asum = asum + alo + ahi;
  }
  partial += xscale * (d * __to<f32>(isum) + m * __to<f32>(asum));
  u = u + 32;
}
