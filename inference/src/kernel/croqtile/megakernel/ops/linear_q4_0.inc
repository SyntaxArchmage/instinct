// type 1 Q4_0 weights, int8 activation plane: lane takes units lane, lane+32, ...
// Per unit: integer dot of (nibble - 8) with the int8 values, then * d * activation scale.
mutable s64 u = lane;
while (u < units32) {
  s64 boff = w_row + u * 18;
  f32 d = __to<f32>(wh.at(boff / 2));
  f32 xscale = act.at(xs_off + u);
  mutable s32 isum = 0;
  foreach i in [16] {
    s32 byte = __to<s32>(wb.at(boff + 2 + i));
    s32 lo = (byte & 15) - 8;
    s32 hi = (byte >> 4) - 8;
    isum = isum + lo * __to<s32>(q8.at(x_off + u * 32 + i)) + hi * __to<s32>(q8.at(x_off + u * 32 + 16 + i));
  }
  partial += d * xscale * __to<f32>(isum);
  u = u + 32;
}
