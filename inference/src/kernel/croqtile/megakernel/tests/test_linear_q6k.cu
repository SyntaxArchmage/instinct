// LINEAR op type 4 (Q6_K weights x f32 activation, not quantized). Real lm_head-style shape
// in_dim=5120, out_dim=45 with batch 3 and batch 1, plus a small in_dim=256 case with all five epilogues.
#include "mk_test_common.h"


static int run_case(int in_dim, int out_dim, int batch, int epi, uint32_t seed) {
    const int sbs = in_dim / 256;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> x(batch * in_dim), epi_data(batch * out_dim), bias(out_dim), scale(out_dim);
    for (auto& v : x) v = ud(gen);
    for (auto& v : epi_data) v = ud(gen);
    for (auto& v : bias) v = ud(gen);
    for (auto& v : scale) v = 0.5f + ud(gen) * 0.25f;

    // Q6_K super-blocks (210 B): ql[128] @0, qh[64] @128, scales[16] s8 @192, d f16 @208.
    std::vector<uint8_t> wq((size_t)out_dim * sbs * 210);
    for (int b = 0; b < out_dim * sbs; ++b) {
        uint8_t* blk = &wq[(size_t)b * 210];
        for (int i = 0; i < 192; ++i) blk[i] = (uint8_t)(gen() & 255);
        for (int i = 0; i < 16; ++i) blk[192 + i] = (uint8_t)(gen() & 255);
        const uint16_t d = f2h(0.0005f + 0.00015f * (gen() % 10));
        std::memcpy(blk + 208, &d, 2);
    }

    Mk mk;
    const int64_t w_off = mk.add_w(wq.data(), wq.size());
    const int64_t bias_off = mk.add_w_f32(bias), scale_off = mk.add_w_f32(scale);

    // Activation arena: [x f32][epi data][out]. No quantized plane for type 4.
    const int64_t a_x = 0, a_epi = x.size(), a_out = a_epi + epi_data.size();
    mk.act.assign(a_out + batch * out_dim + 8, -7.0f);
    std::copy(x.begin(), x.end(), mk.act.begin() + a_x);
    std::copy(epi_data.begin(), epi_data.end(), mk.act.begin() + a_epi);
    mk.row({3, w_off, a_x, a_out, 4, batch, in_dim, out_dim, epi, a_epi, bias_off, scale_off, 0, 0});
    mk.run();

    std::vector<float> ref(batch * out_dim);
    for (int t = 0; t < batch; ++t)
        for (int r = 0; r < out_dim; ++r) {
            double acc = 0;
            for (int sb = 0; sb < sbs; ++sb) {
                const uint8_t* blk = &wq[((size_t)r * sbs + sb) * 210];
                uint16_t db; std::memcpy(&db, blk + 208, 2);
                const double d = h2f(db);
                for (int g = 0; g < 8; ++g) {
                    const int rem = g & 3, chunk = g >> 2;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t low_byte = blk[chunk * 64 + (rem & 1) * 32 + l];
                        const int nib = (rem >> 1) ? (low_byte >> 4) : (low_byte & 15);
                        const int qh_bits = (blk[128 + chunk * 32 + l] >> (2 * rem)) & 3;
                        const int q = (nib | (qh_bits << 4)) - 32;
                        const int8_t sc = (int8_t)blk[192 + g * 2 + (l >> 4)];
                        const double w = d * sc * q;
                        acc += w * x[t * in_dim + sb * 256 + g * 32 + l];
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
    std::snprintf(name, sizeof name, "linear q6k in=%d out=%d batch=%d epi=%d", in_dim, out_dim, batch, epi);
    return compare_f32(name, mk.act.data() + a_out, ref.data(), ref.size(), 2e-4f, 2e-4f) ? 1 : 0;
}

int main() {
    int bad = 0;
    for (int epi = 0; epi < 5; ++epi) bad += run_case(256, 7, 3, epi, 400 + epi);
    bad += run_case(256, 7, 1, 0, 410);
    bad += run_case(5120, 45, 3, 0, 420);
    bad += run_case(5120, 45, 1, 0, 421);
    std::puts(bad == 0 ? "PASS linear_q6k" : "FAIL linear_q6k");
    return bad == 0 ? 0 : 1;
}
