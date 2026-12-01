// op 3 LINEAR. One warp owns one (token, row) output; lane L accumulates a partial dot over its
// share of the row, the warp reduces through shared memory (sync.barrier : thread is __syncwarp,
// so warps may run different trip counts), lane 0 applies the epilogue and stores.
// Type fragments (ops/linear_<type>.inc) are included inside their own if-block and must ADD this
// lane's partial dot into `partial`. Variables they can read: lane, row, tkn, in_dim, w_row (byte
// offset of this row in the weight arena), x_off (f32: a_off of the token row; int8: q_off of the
// token row), xs_off (scales a_off of the token row, one f32 per 32 values), warp, units32.
if (op == 3) {
  s64 w_off = prog.at(pc, 1);
  s64 x_base = prog.at(pc, 2);
  s64 out_off = prog.at(pc, 3);
  s64 type = prog.at(pc, 4);
  s64 batch = prog.at(pc, 5);
  s64 in_dim = prog.at(pc, 6);
  s64 out_dim = prog.at(pc, 7);
  s64 epi = prog.at(pc, 8);
  s64 epi_off = prog.at(pc, 9);
  s64 bias_off = prog.at(pc, 10);
  s64 scale_off = prog.at(pc, 11);
  s64 xs_base = prog.at(pc, 12);
  s64 warp = t / 32;
  s64 lane = t % 32;
  s64 units32 = in_dim / 32;
  s64 row_bytes = in_dim * 4;
  if (type == 1) { row_bytes = units32 * 18; }
  if (type == 2) { row_bytes = units32 * 20; }
  if (type == 3) { row_bytes = (in_dim / 256) * 176; }
  if (type == 4) { row_bytes = (in_dim / 256) * 210; }
  s64 items = out_dim * batch;
  shared f32 [128] red;
  mutable s64 it = bx * 4 + warp;
  while (it < items) {
    s64 tkn = it / out_dim;
    s64 row = it % out_dim;
    s64 w_row = w_off + row * row_bytes;
    s64 x_off = x_base + tkn * in_dim;
    s64 xs_off = xs_base + tkn * units32;
    f32 partial{0.0f};
    if (type == 0) {
#include "ops/linear_f32.inc"
    }
    if (type == 1) {
#include "ops/linear_q4_0.inc"
    }
    if (type == 2) {
#include "ops/linear_q4_1.inc"
    }
    if (type == 3) {
#include "ops/linear_q5k.inc"
    }
    if (type == 4) {
#include "ops/linear_q6k.inc"
    }
    red.at(t) = partial;
    sync.barrier : thread;
    if (lane < 16) { red.at(t) = red.at(t) + red.at(t + 16); }
    sync.barrier : thread;
    if (lane < 8) { red.at(t) = red.at(t) + red.at(t + 8); }
    sync.barrier : thread;
    if (lane < 4) { red.at(t) = red.at(t) + red.at(t + 4); }
    sync.barrier : thread;
    if (lane < 2) { red.at(t) = red.at(t) + red.at(t + 2); }
    sync.barrier : thread;
    if (lane < 1) { red.at(t) = red.at(t) + red.at(t + 1); }
    sync.barrier : thread;
    if (lane == 0) {
      f32 v = red.at(warp * 32);
      s64 index = tkn * out_dim + row;
      if (epi == 1) { v = v + act.at(epi_off + index); }
      if (epi == 2) {
        f32 g = act.at(epi_off + index);
        v = v * (g / (1.0f + __exp(-g)));
      }
      if (epi == 3) { v = 1.0f / (1.0f + __exp(-v)); }
      if (epi == 4) {
        f32 z = v + wf.at(bias_off / 4 + row);
        f32 sp = z;
        if (z <= 20.0f) { sp = __log(1.0f + __exp(z)); }
        v = sp * wf.at(scale_off / 4 + row);
      }
      act.at(out_off + index) = v;
    }
    sync.barrier : thread;
    it = it + MK_BLOCKS * 4;
  }
}
