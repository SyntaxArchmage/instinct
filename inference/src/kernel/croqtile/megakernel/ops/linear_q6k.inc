// type 4 Q6_K weights, f32 activation (not quantized: act index x_off is the f32 token row).
// Super-block sbi of 256 values, groups g = 0..7 of 32 values, lane takes element `lane` of each group.
// Per element: w = d * scale * q with q = (nibble | 2-bit high << 4) - 32, as in Q6_KBlock::warp_value.
mutable s64 sbi = 0;
s64 n_sb = in_dim / 256;
while (sbi < n_sb) {
  s64 blk = w_row + sbi * 210;
  f32 d = __to<f32>(wh.at(blk / 2 + 104));
  mutable s64 g = 0;
  while (g < 8) {
    s64 chunk = g / 4;
    s64 rem = g - chunk * 4;
    s64 rem_hi = rem / 2;
    s64 p2 = rem - rem_hi * 2;
    s32 lb = __to<s32>(wb.at(blk + chunk * 64 + p2 * 32 + lane));
    s32 nib = rem_hi == 1 ? lb / 16 : lb - (lb / 16) * 16;
    s32 qh_b = __to<s32>(wb.at(blk + 128 + chunk * 32 + lane));
    mutable s64 k = 0;
    mutable s32 pw = 1;
    while (k < rem) {
      pw = pw * 4;
      k = k + 1;
    }
    s32 hb = qh_b / pw;
    s32 qh_bits = hb - (hb / 4) * 4;
    s32 q = nib + qh_bits * 16 - 32;
    s32 sraw = __to<s32>(wb.at(blk + 192 + g * 2 + lane / 16));
    s32 sc = sraw >= 128 ? sraw - 256 : sraw;
    f32 wv = d * __to<f32>(sc) * __to<f32>(q);
    partial += wv * act.at(x_off + sbi * 256 + g * 32 + lane);
    g = g + 1;
  }
  sbi = sbi + 1;
}
