// op 0 EMBED: out[row, unit*32 + lane] = dequant(Q4_0 block of token row). One warp per (row, unit).
if (op == 0) {
  s64 w_off = prog.at(pc, 1);
  s64 tok_off = prog.at(pc, 2);
  s64 out_off = prog.at(pc, 3);
  s64 batch = prog.at(pc, 4);
  s64 width = prog.at(pc, 5);
  s64 units = width / 32;
  s64 total = batch * units;
  s64 warp = t / 32;
  s64 lane = t % 32;
  mutable s64 it = bx * 4 + warp;
  while (it < total) {
    s64 row = it / units;
    s64 unit = it % units;
    s64 token = tok.at(tok_off + row);
    s64 boff = w_off + (token * units + unit) * 18;
    f32 d = __to<f32>(wh.at(boff / 2));
    s32 byte = __to<s32>(wb.at(boff + 2 + (lane % 16)));
    s32 q = lane < 16 ? (byte & 15) : (byte >> 4);
    act.at(out_off + row * width + unit * 32 + lane) = d * __to<f32>(q - 8);
    it = it + MK_BLOCKS * 4;
  }
}
