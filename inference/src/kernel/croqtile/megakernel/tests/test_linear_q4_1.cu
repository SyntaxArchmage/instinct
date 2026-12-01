// LINEAR op type 2 (Q4_1 weights x int8 activation plane). Real ffn_down shape in_dim=17408,
// out_dim=33 with batch 3 and batch 1, plus a small in_dim=256 case with all five epilogues.
#include "mk_test_common.h"


static int run_case(int in_dim, int out_dim, int batch, int epi, uint32_t seed) {
    const int units = in_dim / 32;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> x(batch * in_dim), epi_data(batch * out_dim), bias(out_dim), scale(out_dim);
    for (auto& v : x) v = ud(gen);
    for (auto& v : epi_data) v = ud(gen);
    for (auto& v : bias) v = ud(gen);
    for (auto& v : scale) v = 0.5f + ud(gen) * 0.25f;

    // Q4_1 blocks: d f16 @0, m f16 @2, qs[16] @4.
    std::vector<uint8_t> wq(out_dim * units * 20);
    for (int b = 0; b < out_dim * units; ++b) {
        const uint16_t d = f2h(0.002f + 0.0005f * (gen() % 16));
        const uint16_t m = f2h(-0.05f + 0.005f * (gen() % 21));
        std::memcpy(&wq[b * 20], &d, 2);
        std::memcpy(&wq[b * 20 + 2], &m, 2);
        for (int i = 0; i < 16; ++i) wq[b * 20 + 4 + i] = (uint8_t)(gen() & 255);
    }

    Mk mk;
    const int64_t w_off = mk.add_w(wq.data(), wq.size());
    const int64_t bias_off = mk.add_w_f32(bias), scale_off = mk.add_w_f32(scale);

    // Activation arena: [x][scales][epi data][out].
    std::vector<int8_t> q; std::vector<float> qs;
    quantize_host(x, q, qs);
    const int64_t a_x = 0, a_xs = x.size(), a_epi = a_xs + qs.size(), a_out = a_epi + epi_data.size();
    mk.act.assign(a_out + batch * out_dim + 8, -7.0f);
    std::copy(x.begin(), x.end(), mk.act.begin() + a_x);
    std::copy(qs.begin(), qs.end(), mk.act.begin() + a_xs);
    std::copy(epi_data.begin(), epi_data.end(), mk.act.begin() + a_epi);
    mk.q8 = q;
    mk.row({3, w_off, 0, a_out, 2, batch, in_dim, out_dim, epi, a_epi, bias_off, scale_off, a_xs, 1});
    mk.run();

    std::vector<float> ref(batch * out_dim);
    for (int t = 0; t < batch; ++t)
        for (int r = 0; r < out_dim; ++r) {
            double acc = 0;
            for (int u = 0; u < units; ++u) {
                const uint8_t* blk = &wq[(r * units + u) * 20];
                uint16_t db, mb; std::memcpy(&db, blk, 2); std::memcpy(&mb, blk + 2, 2);
                const double d = h2f(db), m = h2f(mb);
                long isum = 0, asum = 0;
                for (int i = 0; i < 16; ++i) {
                    const long alo = q[t * in_dim + u * 32 + i], ahi = q[t * in_dim + u * 32 + 16 + i];
                    isum += (blk[4 + i] & 15) * alo + (blk[4 + i] >> 4) * ahi;
                    asum += alo + ahi;
                }
                acc += (double)qs[t * units + u] * (d * isum + m * asum);
            }
            float v = (float)acc;
            const int idx = t * out_dim + r;
            if (epi == 1) v += epi_data[idx];
            if (epi == 2) v *= silu_f(epi_data[idx]);
            if (epi == 3) v = sigmoid_f(v);
            if (epi == 4) { const float z = v + bias[r]; v = (z > 20.0f ? z : std::log(1.0f + std::exp(z))) * scale[r]; }
            ref[idx] = v;
        }
    char name[96];
    std::snprintf(name, sizeof name, "linear q4_1 in=%d out=%d batch=%d epi=%d", in_dim, out_dim, batch, epi);
    return compare_f32(name, mk.act.data() + a_out, ref.data(), ref.size(), 2e-4f, 2e-4f) ? 1 : 0;
}

int main() {
    int bad = 0;
    for (int epi = 0; epi < 5; ++epi) bad += run_case(256, 7, 3, epi, 200 + epi);
    bad += run_case(256, 7, 1, 0, 210);
    bad += run_case(17408, 33, 3, 0, 220);
    bad += run_case(17408, 33, 1, 0, 221);
    std::puts(bad == 0 ? "PASS linear_q4_1" : "FAIL linear_q4_1");
    return bad == 0 ? 0 : 1;
}
