// ATTN op: single-token decode attention over the KV cache, checked against a double CPU reference.
// Cases: a small shape (heads 4, kv_heads 2, width 32, batch 5) and two realistic shapes
// (heads 24, kv_heads 4, width 256, batch 3) with pasts that hit tile boundaries and a long tail.
#include "mk_test_common.h"

static float sigmoid_d(double x) { return (float)(1.0 / (1.0 + std::exp(-x))); }

static int run_case(const char* name, int heads, int kv_heads, int width, const std::vector<int>& pasts, unsigned seed) {
    const int batch = (int)pasts.size();
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);

    // Activation arena: [q][qg][out]; qg holds 2*width per (row, head), gate at 2*offset + width + d.
    const size_t q_n = (size_t)batch * heads * width;
    const int64_t a_q = 0, a_qg = (int64_t)q_n, a_out = a_qg + 2 * (int64_t)q_n;
    std::vector<float> q(q_n), qg(2 * q_n), out_ref(q_n);
    for (auto& v : q) v = 1.5f * ud(gen);
    for (auto& v : qg) v = 2.0f * ud(gen);

    // State arena: per row a K block and a V block of (past+1) * kv_heads * width floats.
    Mk mk;
    std::vector<int64_t> k_off(batch), v_off(batch);
    size_t st_n = 0;
    for (int b = 0; b < batch; ++b) {
        k_off[b] = (int64_t)st_n;
        st_n += (size_t)(pasts[b] + 1) * kv_heads * width;
        v_off[b] = (int64_t)st_n;
        st_n += (size_t)(pasts[b] + 1) * kv_heads * width;
    }
    mk.st.resize(st_n);
    for (auto& v : mk.st) v = ud(gen);

    mk.act.assign(a_out + q_n + 8, -7.0f);
    std::copy(q.begin(), q.end(), mk.act.begin() + a_q);
    std::copy(qg.begin(), qg.end(), mk.act.begin() + a_qg);
    for (int b = 0; b < batch; ++b) mk.seq(k_off[b], v_off[b], 0, 0, pasts[b]);
    mk.row({8, a_q, a_qg, a_out, 0, batch, heads, kv_heads, width});
    mk.run();

    // Reference in double: scores, exact softmax over keys 0..past, gated output.
    const int group = heads / kv_heads;
    const double norm = std::sqrt((double)width);
    for (int b = 0; b < batch; ++b) {
        const int past = pasts[b];
        for (int h = 0; h < heads; ++h) {
            const int kvh = h / group;
            const size_t off = ((size_t)b * heads + h) * width;
            std::vector<double> s(past + 1);
            double mx = -1e300;
            for (int key = 0; key <= past; ++key) {
                const float* kp = &mk.st[k_off[b] + ((size_t)key * kv_heads + kvh) * width];
                double dot = 0;
                for (int d = 0; d < width; ++d) dot += (double)q[off + d] * kp[d];
                s[key] = dot / norm;
                mx = std::max(mx, s[key]);
            }
            double den = 0;
            for (int key = 0; key <= past; ++key) { s[key] = std::exp(s[key] - mx); den += s[key]; }
            for (int d = 0; d < width; ++d) {
                double acc = 0;
                for (int key = 0; key <= past; ++key) {
                    const float* vp = &mk.st[v_off[b] + ((size_t)key * kv_heads + kvh) * width];
                    acc += s[key] * vp[d];
                }
                const float gate = qg[2 * off + width + d];
                out_ref[off + d] = (float)(acc / den) * sigmoid_d(gate);
            }
        }
    }
    return compare_f32(name, mk.act.data() + a_out, out_ref.data(), q_n, 2e-4f, 2e-4f);
}

int main() {
    int bad = 0;
    bad += run_case("attn small h4 kv2 w32 past{0,15,16,17,200}", 4, 2, 32, {0, 15, 16, 17, 200}, 1);
    bad += run_case("attn real h24 kv4 w256 past{0,16,17}", 24, 4, 256, {0, 16, 17}, 2);
    bad += run_case("attn real h24 kv4 w256 past{15,200,1000}", 24, 4, 256, {15, 200, 1000}, 3);
    std::puts(bad == 0 ? "PASS attention" : "FAIL attention");
    return bad == 0 ? 0 : 1;
}
