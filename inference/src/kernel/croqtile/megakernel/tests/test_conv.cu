// CONV op: causal depthwise conv over a ring-buffer window + SiLU, then ring store of the new input.
// Batch 3 with pasts 0, 2, 3, 7 (wrapping the taps=4 ring) at realistic channels, plus a small case.
#include "mk_test_common.h"

static float silu_h(float x) { return x / (1.0f + std::exp(-x)); }

static int run_case(const char* name, int batch, int channels, int taps, const std::vector<int> pasts,
                    unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> weight(channels * taps), x(batch * channels);
    for (auto& v : weight) v = ud(gen) * 0.5f;
    for (auto& v : x) v = ud(gen) * 2.0f;
    // Window per sequence: [taps][channels] f32 in st; initial contents random.
    std::vector<float> win(batch * taps * channels);
    for (auto& v : win) v = ud(gen) * 2.0f;

    Mk mk;
    const int64_t w_off = mk.add_w_f32(weight);
    const int64_t a_x = 0, a_out = batch * channels;
    mk.act.assign(a_out + batch * channels + 16, -7.0f);
    std::copy(x.begin(), x.end(), mk.act.begin() + a_x);
    // State arena: each sequence has its own window, placed at multiples of 16 floats.
    const int64_t stride = (taps * channels + 15) / 16 * 16;
    mk.st.assign(batch * stride + 16, 0.0f);
    for (int b = 0; b < batch; ++b)
        std::copy(win.begin() + b * taps * channels, win.begin() + (b + 1) * taps * channels,
                  mk.st.begin() + b * stride);
    for (int b = 0; b < batch; ++b) mk.seq(0, 0, b * stride, 0, pasts[b]);
    mk.row({4, a_x, w_off, a_out, 0, batch, channels, taps});
    mk.run();

    // CPU reference, native semantics: output reads window slots (past+1+j)%taps for j<taps-1,
    // the new input for the last tap; then slot past%taps gets the new input.
    std::vector<float> ref(batch * channels), ref_win(batch * stride, 0.0f);
    for (int b = 0; b < batch; ++b) {
        const int past = pasts[b];
        float* W = ref_win.data() + b * stride;
        std::copy(win.begin() + b * taps * channels, win.begin() + (b + 1) * taps * channels, W);
        for (int c = 0; c < channels; ++c) {
            double acc = 0;
            for (int j = 0; j < taps; ++j) {
                const float v = j == taps - 1 ? x[b * channels + c] : W[((past + 1 + j) % taps) * channels + c];
                acc += (double)weight[c * taps + j] * v;
            }
            ref[b * channels + c] = silu_h((float)acc);
        }
        for (int c = 0; c < channels; ++c) W[(past % taps) * channels + c] = x[b * channels + c];
    }
    // Only the window of each sequence is state; compare the full stride so untouched slots are checked too.
    int bad = 0;
    bad += compare_f32((std::string(name) + " out").c_str(), mk.act.data() + a_out, ref.data(), ref.size(), 1e-4f, 1e-4f);
    std::vector<float> got_win(batch * stride), exp_win(batch * stride);
    for (int b = 0; b < batch; ++b) {
        std::copy(mk.st.begin() + b * stride, mk.st.begin() + b * stride + taps * channels, got_win.begin() + b * stride);
        std::copy(ref_win.begin() + b * stride, ref_win.begin() + b * stride + taps * channels, exp_win.begin() + b * stride);
    }
    for (int b = 0; b < batch; ++b)
        bad += compare_f32((std::string(name) + " window").c_str(), got_win.data() + b * stride,
                           exp_win.data() + b * stride, taps * channels, 0, 0);
    return bad;
}

int main() {
    int bad = 0;
    bad += run_case("conv small", 3, 10, 4, {0, 2, 3}, 11);
    bad += run_case("conv small wrap", 3, 10, 4, {0, 2, 7}, 12);
    bad += run_case("conv 10240x4", 3, 10240, 4, {0, 2, 3}, 21);
    bad += run_case("conv 10240x4 wrap", 3, 10240, 4, {0, 2, 7}, 22);
    std::puts(bad == 0 ? "PASS conv" : "FAIL conv");
    return bad == 0 ? 0 : 1;
}
