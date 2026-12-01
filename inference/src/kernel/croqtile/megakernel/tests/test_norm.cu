// NORM op: Rms with weight (realistic 5120), per-head q norm (strided, in-place-free),
// GDN L2 with groups, RmsSilu with gate. Host reference follows native norm().
#include "mk_test_common.h"

struct NormCase {
    int rows, width, x_stride, out_stride, groups, kind, x_batch, out_batch, batch;
    bool weight, in_place;
};

static int run_norm(const char* name, NormCase c) {
    std::mt19937 gen(7 + c.rows + c.width + c.kind);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    const float eps = 1e-6f;
    // Input buffer: enough for strided rows.
    const size_t x_len = (size_t)c.rows * c.width * 2 + 4096; // generous, rows addressed by strides
    std::vector<float> x(x_len);
    for (auto& v : x) v = ud(gen) * 3.0f;
    std::vector<float> w(c.width);
    for (auto& v : w) v = 0.5f + ud(gen) * 0.5f;
    std::vector<float> gate((size_t)c.rows * c.width);
    for (auto& v : gate) v = ud(gen) * 4.0f;

    Mk mk;
    const int64_t w_off = c.weight ? mk.add_w_f32(w) : -1;
    const int64_t x_off = 0;
    const int64_t gate_off = x_len;
    const int groups0 = c.groups > 0 ? c.groups : c.rows;
    size_t out_len = 0;  // span of the strided output rows
    for (int r = 0; r < c.rows; ++r) {
        const size_t on = (size_t)(r / groups0) * c.out_batch + (size_t)(r % groups0) * c.out_stride;
        out_len = std::max(out_len, on + c.width);
    }
    out_len += 64;
    const int64_t out_off = c.in_place ? x_off : (int64_t)(gate_off + gate.size());
    mk.act.assign(x_len + gate.size() + out_off + out_len, -9.0f);  // x, gate and out never overlap except in-place
    std::copy(x.begin(), x.end(), mk.act.begin() + x_off);
    std::copy(gate.begin(), gate.end(), mk.act.begin() + gate_off);
    mk.row({1, x_off, w_off, gate_off, out_off, c.rows, c.width, c.x_stride, c.out_stride,
            (int64_t)llround(eps * 1e12), c.kind, c.groups, c.x_batch, c.out_batch});
    mk.run();

    // Reference, native semantics: row index r maps to (r / groups, r % groups) for the strides.
    const int groups = groups0;
    std::vector<float> out_ref(out_len, 0.0f);
    for (int r = 0; r < c.rows; ++r) {
        const size_t in = (size_t)(r / groups) * c.x_batch + (size_t)(r % groups) * c.x_stride;
        const size_t on = (size_t)(r / groups) * c.out_batch + (size_t)(r % groups) * c.out_stride;
        double sum = 0;
        for (int d = 0; d < c.width; ++d) sum += (double)x[in + d] * x[in + d];
        const float total = (float)sum;
        const float inv = 1.0f / std::sqrt((c.kind == 1 ? total : total / c.width) + eps);
        for (int d = 0; d < c.width; ++d) {
            float v = x[in + d] * inv;
            if (c.weight) v *= w[d];
            if (c.kind == 2) { const float g = gate[(size_t)r * c.width + d]; v *= g / (1.0f + std::exp(-g)); }
            out_ref[on + d] = v;  // written to out_off + on + d
        }
    }
    // Compare the strided output rows only.
    std::vector<float> got, want;
    for (int r = 0; r < c.rows; ++r) {
        const size_t on = (size_t)(r / groups) * c.out_batch + (size_t)(r % groups) * c.out_stride;
        for (int d = 0; d < c.width; ++d) { got.push_back(mk.act[out_off + on + d]); want.push_back(out_ref[on + d]); }
    }
    char what[96];
    std::snprintf(what, sizeof what, "norm %s", name);
    const int bad = compare_f32(what, got.data(), want.data(), got.size(), 2e-5f, 2e-5f);
    return bad;
}

int main() {
    int bad = 0;
    // Plain RMS norm with weight, realistic hidden size, batch 3.
    bad += run_norm("rms5120", {3, 5120, 5120, 5120, 0, 0, 5120, 5120, 3, true, false});
    // Per-head q norm: rows = batch*heads = 3*24, width 256, read interleaved q/gate stride 512.
    bad += run_norm("qhead", {3 * 24, 256, 512, 256, 0, 0, 0, 0, 3, true, false});
    // GDN L2 with groups: rows = batch*2*16, width 128, groups 32, no weight, batch strides 10240.
    bad += run_norm("gdn_l2", {3 * 2 * 16, 128, 128, 128, 32, 1, 10240, 10240, 3, false, false});
    // RmsSilu with gate and weight, width 128, rows = batch*48.
    bad += run_norm("rmssilu", {3 * 48, 128, 128, 128, 0, 2, 0, 0, 3, true, false});
    // In-place RMS norm, small width.
    bad += run_norm("inplace", {5, 96, 96, 96, 0, 0, 96, 96, 1, true, true});
    std::puts(bad == 0 ? "PASS norm" : "FAIL norm");
    return bad == 0 ? 0 : 1;
}
