// LINEAR op: F32 and Q4_0 weights x all five epilogues, ragged out_dim, batch 3.
// Q4_0 uses the int8 activation plane, quantized on the host with the shared rule.
#include "mk_test_common.h"


static int run_case(int type, int epi) {
    const int batch = 3, in_dim = 128, out_dim = 37, units = in_dim / 32;
    std::mt19937 gen(100 + type * 10 + epi);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> x(batch * in_dim), epi_data(batch * out_dim), bias(out_dim), scale(out_dim);
    for (auto& v : x) v = ud(gen);
    for (auto& v : epi_data) v = ud(gen);
    for (auto& v : bias) v = ud(gen);
    for (auto& v : scale) v = 0.5f + ud(gen) * 0.25f;

    Mk mk;
    std::vector<float> wf32;           // F32 weights (type 0) and their reference
    std::vector<uint8_t> wq;           // Q4_0 blocks (type 1)
    if (type == 0) {
        wf32.resize(out_dim * in_dim);
        for (auto& v : wf32) v = ud(gen);
    } else {
        wq.resize(out_dim * units * 18);
        for (int b = 0; b < out_dim * units; ++b) {
            const uint16_t d = f2h(0.005f + 0.0005f * (gen() % 40));
            std::memcpy(&wq[b * 18], &d, 2);
            for (int i = 0; i < 16; ++i) wq[b * 18 + 2 + i] = (uint8_t)(gen() & 255);
        }
    }
    const int64_t w_off = type == 0 ? mk.add_w(wf32.data(), wf32.size() * 4) : mk.add_w(wq.data(), wq.size());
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
    const int quantized = type == 0 ? 0 : 1;
    mk.row({3, w_off, quantized ? 0 : a_x, a_out, type, batch, in_dim, out_dim, epi, a_epi, bias_off, scale_off, a_xs, quantized});
    mk.run();

    std::vector<float> ref(batch * out_dim);
    for (int t = 0; t < batch; ++t)
        for (int r = 0; r < out_dim; ++r) {
            double acc = 0;
            if (type == 0) {
                for (int k = 0; k < in_dim; ++k) acc += (double)wf32[r * in_dim + k] * x[t * in_dim + k];
            } else {
                for (int u = 0; u < units; ++u) {
                    const uint8_t* blk = &wq[(r * units + u) * 18];
                    uint16_t db; std::memcpy(&db, blk, 2);
                    long isum = 0;
                    for (int i = 0; i < 16; ++i) {
                        isum += ((blk[2 + i] & 15) - 8) * (long)q[t * in_dim + u * 32 + i];
                        isum += ((blk[2 + i] >> 4) - 8) * (long)q[t * in_dim + u * 32 + 16 + i];
                    }
                    acc += (double)h2f(db) * qs[t * units + u] * isum;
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
    char name[64];
    std::snprintf(name, sizeof name, "linear type=%d epi=%d", type, epi);
    return compare_f32(name, mk.act.data() + a_out, ref.data(), ref.size(), 2e-4f, 2e-4f);
}

int main() {
    int bad = 0;
    for (int type : {0, 1})
        for (int epi = 0; epi < 5; ++epi) bad += run_case(type, epi);
    std::puts(bad == 0 ? "PASS linear" : "FAIL linear");
    return bad == 0 ? 0 : 1;
}
