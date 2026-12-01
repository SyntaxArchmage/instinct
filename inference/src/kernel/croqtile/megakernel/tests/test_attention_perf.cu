// Timing of the ATTN op alone at long context (not a correctness test): the CroqTile attention fragment
// on real Qwen dims (24 heads, 4 kv heads, width 256) at several batch sizes and past lengths.
#include "mk_test_common.h"

static void run(int batch, int past) {
    const int heads = 24, kv_heads = 4, width = 256, kv_dim = kv_heads * width;
    std::mt19937 gen(5);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    Mk mk;
    const int64_t q_off = 0, qg_off = q_off + (int64_t)batch * heads * width;
    const int64_t out_off = qg_off + (int64_t)batch * heads * width * 2;
    mk.act.assign(out_off + (size_t)batch * heads * width + 64, 0.0f);
    for (int64_t i = 0; i < out_off; ++i) mk.act[i] = 0.1f * ud(gen);
    const size_t per_seq = (size_t)(past + 1) * kv_dim;
    mk.st.assign(2 * per_seq * batch + 64, 0.0f);
    for (auto& v : mk.st) v = 0.1f * ud(gen);
    for (int b = 0; b < batch; ++b) mk.seq((int64_t)(2 * b * per_seq), (int64_t)((2 * b + 1) * per_seq), 0, 0, past);
    mk.row({8, q_off, qg_off, out_off, 0, batch, heads, kv_heads, width});
    mk.run();            // warm-up (first launch also pays one-time costs)
    mk.run();
    std::printf("attention B=%d past=%d: tasks=%d (row,head), kernel %.3f ms\n", batch, past, batch * heads, mk.kernel_ms);
}

int main() {
    for (int past : {127, 1023, 4095}) run(1, past);
    for (int batch : {4, 16}) run(batch, 4095);
    return 0;
}
