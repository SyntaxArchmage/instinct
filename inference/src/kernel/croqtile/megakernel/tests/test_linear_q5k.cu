// LINEAR op type 3 (Q5_K weights x int8 activation plane). Real ssm_out shape in_dim=6144,
// out_dim=37 with batch 3 and batch 1, plus a small in_dim=256 case with all five epilogues.
#include "mk_test_common.h"


// Q5_K scale_min from README: g<4 direct, else packed high 6-bit pair.
static void scale_min(const uint8_t* s, int g, int& sc, int& mn) {
    if (g < 4) {
        sc = s[g] & 63;
        mn = s[4 + g] & 63;
    } else {
        const int i = g - 4;
        sc = (s[8 + i] & 15) | ((s[i] >> 6) << 4);
        mn = (s[8 + i] >> 4) | ((s[4 + i] >> 6) << 4);
    }
}

static int run_case(int in_dim, int out_dim, int batch, int epi, uint32_t seed) {
    const int units = in_dim / 32, sbs = in_dim / 256;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> x(batch * in_dim), epi_data(batch * out_dim), bias(out_dim), scale(out_dim);
    for (auto& v : x) v = ud(gen);
    for (auto& v : epi_data) v = ud(gen);
    for (auto& v : bias) v = ud(gen);
    for (auto& v : scale) v = 0.5f + ud(gen) * 0.25f;

    // Q5_K super-blocks (176 B): d f16 @0, dmin f16 @2, scales[12] @4, qh[32] @16, qs[128] @48.
    std::vector<uint8_t> wq((size_t)out_dim * sbs * 176);
    for (int b = 0; b < out_dim * sbs; ++b) {
        uint8_t* blk = &wq[(size_t)b * 176];
        const uint16_t d = f2h(0.001f + 0.0005f * (gen() % 8));
        const uint16_t dmin = f2h(0.001f + 0.0005f * (gen() % 8));
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, &dmin, 2);
        for (int i = 4; i < 176; ++i) blk[i] = (uint8_t)(gen() & 255);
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
    mk.row({3, w_off, 0, a_out, 3, batch, in_dim, out_dim, epi, a_epi, bias_off, scale_off, a_xs, 1});
    mk.run();

    std::vector<float> ref(batch * out_dim);
    for (int t = 0; t < batch; ++t)
        for (int r = 0; r < out_dim; ++r) {
            double acc = 0;
            for (int sb = 0; sb < sbs; ++sb) {
                const uint8_t* blk = &wq[((size_t)r * sbs + sb) * 176];
                uint16_t db, dmb; std::memcpy(&db, blk, 2); std::memcpy(&dmb, blk + 2, 2);
                const double d = h2f(db), dmin = h2f(dmb);
                for (int g = 0; g < 8; ++g) {
                    int sc, mn;
                    scale_min(blk + 4, g, sc, mn);
                    const int unit = sb * 8 + g;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t ql = blk[48 + (g >> 1) * 32 + l];
                        const int low = (g & 1) ? (ql >> 4) : (ql & 15);
                        const int high = (blk[16 + l] >> g) & 1;
                        const int wq_val = low | (high << 4);
                        const double w = d * sc * wq_val - dmin * mn;
                        acc += w * ((double)qs[t * units + unit] * q[t * in_dim + unit * 32 + l]);
                    }
                }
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
    std::snprintf(name, sizeof name, "linear q5k in=%d out=%d batch=%d epi=%d", in_dim, out_dim, batch, epi);
    return compare_f32(name, mk.act.data() + a_out, ref.data(), ref.size(), 2e-4f, 2e-4f) ? 1 : 0;
}

int main() {
    int bad = 0;
    for (int epi = 0; epi < 5; ++epi) bad += run_case(256, 7, 3, epi, 300 + epi);
    bad += run_case(256, 7, 1, 0, 310);
    bad += run_case(6144, 37, 3, 0, 320);
    bad += run_case(6144, 37, 1, 0, 321);
    std::puts(bad == 0 ? "PASS linear_q5k" : "FAIL linear_q5k");
    return bad == 0 ? 0 : 1;
}
