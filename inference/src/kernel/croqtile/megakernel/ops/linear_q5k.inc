// type 3 Q5_K weights, int8 activation plane. Lane takes element `lane` of each 32-value group G
// (G = global 32-unit index, group g = G - 8*sb inside super-block sb). Per element:
// w = d*sc*q - dmin*mn, and the activation contributes scale_act * q_act, as in the native
// linear_kquant<Q5_KBlock, true> path. The warp covers every element exactly once.
mutable s64 G = 0;
while (G < units32) {
  s64 sb_i = G / 8;
  s64 g = G - sb_i * 8;
  s64 sbase = w_row + sb_i * 176;
  f32 d = __to<f32>(wh.at(sbase / 2));
  f32 dmin = __to<f32>(wh.at(sbase / 2 + 1));
  mutable s32 sc = 0;
  mutable s32 mn = 0;
  if (g < 4) {
    sc = __to<s32>(wb.at(sbase + 4 + g)) & 63;
    mn = __to<s32>(wb.at(sbase + 8 + g)) & 63;
  } else {
    s64 i = g - 4;
    s32 lo_s = __to<s32>(wb.at(sbase + 4 + i));
    s32 hi_s = __to<s32>(wb.at(sbase + 8 + i));
    s32 top = __to<s32>(wb.at(sbase + 12 + i));
    sc = (top & 15) | ((lo_s / 64) * 16);
    mn = (top / 16) | ((hi_s / 64) * 16);
  }
  s64 g_half = g / 2;
  s32 ql_b = __to<s32>(wb.at(sbase + 48 + g_half * 32 + lane));
  s32 low = (g - g_half * 2 == 1) ? ql_b / 16 : ql_b - (ql_b / 16) * 16;
  s32 qh_b = __to<s32>(wb.at(sbase + 16 + lane));
  mutable s64 k = 0;
  mutable s32 pw = 1;
  while (k < g) {
    pw = pw * 2;
    k = k + 1;
  }
  s32 hb = qh_b / pw;
  s32 high = hb - (hb / 2) * 2;
  s32 q = low + high * 16;
  f32 wv = d * __to<f32>(sc) * __to<f32>(q) - dmin * __to<f32>(mn);
  f32 xscale = act.at(xs_off + G);
  s32 qa = __to<s32>(q8.at(x_off + G * 32 + lane));
  partial += wv * (xscale * __to<f32>(qa));
  G = G + 1;
}
