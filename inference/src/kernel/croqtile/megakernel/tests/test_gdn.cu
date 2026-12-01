// GDN op standalone test: realistic dims (heads 48, key_heads 16, key_dim 128, value_dim 128, batch 3),
// a small case, and a case with unaligned arena offsets and a non-zero seq_row0.
// Reference: double-precision CPU recurrence written from the native gdn() semantics.
#include "mk_test_common.h"

struct GdnCase {
    int heads, key_heads, key_dim, value_dim, batch;
    bool odd_offsets;
};

static int run_case(const GdnCase& c, unsigned seed) {
    const int heads = c.heads, key_heads = c.key_heads, kd = c.key_dim, vd = c.value_dim, batch = c.batch;
    const int q_dim = key_heads * kd;
    const int channels = 2 * q_dim + heads * vd;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);

    // Host copies of the inputs (the Mk mirrors are overwritten by run()).
    std::vector<float> qkv(batch * channels), alpha(batch * heads), beta(batch * heads);
    for (auto& v : qkv) v = 0.0f;
    // q and k: small random, L2-normalised per key head (the convolved, normalised form the op expects).
    for (int r = 0; r < batch; ++r) {
        for (int section = 0; section < 2; ++section)
            for (int kh = 0; kh < key_heads; ++kh) {
                float* vec = &qkv[r * channels + section * q_dim + kh * kd];
                double nrm = 0;
                for (int k = 0; k < kd; ++k) { vec[k] = ud(gen); nrm += (double)vec[k] * vec[k]; }
                const float inv = 1.0f / (float)std::sqrt(nrm);
                for (int k = 0; k < kd; ++k) vec[k] *= inv;
            }
        for (int i = 0; i < heads * vd; ++i) qkv[r * channels + 2 * q_dim + i] = 0.5f * ud(gen);
    }
    std::uniform_real_distribution<float> ua(-0.5f, 0.0f), ub(0.0f, 1.0f);
    for (auto& v : alpha) v = ua(gen);
    for (auto& v : beta) v = ub(gen);

    const size_t state_per_seq = (size_t)heads * kd * vd;
    std::vector<std::vector<float>> states(batch, std::vector<float>(state_per_seq));
    for (auto& s : states) for (auto& v : s) v = 0.5f * ud(gen);

    Mk mk;
    // Activation arena: [qkv][alpha][beta][out]. Odd offsets put every region off any alignment.
    const int64_t pad = c.odd_offsets ? 3 : 0;
    const int64_t a_qkv = pad + 5;
    const int64_t a_alpha = a_qkv + qkv.size() + (c.odd_offsets ? 7 : 0);
    const int64_t a_beta = a_alpha + alpha.size() + (c.odd_offsets ? 1 : 0);
    const int64_t a_out = a_beta + beta.size() + (c.odd_offsets ? 11 : 0);
    const size_t out_n = (size_t)batch * heads * vd;
    mk.act.assign(a_out + out_n + 9, -7.0f);
    std::copy(qkv.begin(), qkv.end(), mk.act.begin() + a_qkv);
    std::copy(alpha.begin(), alpha.end(), mk.act.begin() + a_alpha);
    std::copy(beta.begin(), beta.end(), mk.act.begin() + a_beta);

    // State arena: rec offsets are arbitrary f32 indices (odd case: unaligned, with gaps).
    const int64_t seq_row0 = c.odd_offsets ? 1 : 0;
    if (c.odd_offsets) mk.seq(0, 0, 0, 0, 0);  // unused leading seq row
    std::vector<int64_t> rec(batch);
    int64_t cursor = c.odd_offsets ? 13 : 0;
    for (int b = 0; b < batch; ++b) {
        rec[b] = cursor;
        cursor += (int64_t)state_per_seq + (c.odd_offsets ? 5 + b : 0);
    }
    mk.st.assign(cursor + 16, 0.0f);
    for (int b = 0; b < batch; ++b) {
        std::copy(states[b].begin(), states[b].end(), mk.st.begin() + rec[b]);
        mk.seq(0, 0, 0, rec[b], 0);
    }

    mk.row({5, a_qkv, a_alpha, a_beta, a_out, seq_row0, batch, heads, key_heads, kd, vd});
    mk.run();

    // Double-precision reference: out from the updated state, scaled by 1/sqrt(key_dim).
    std::vector<float> ref_out(out_n), ref_state(batch * state_per_seq);
    const double scale = 1.0 / std::sqrt((double)kd);
    for (int r = 0; r < batch; ++r) {
        std::vector<double> S(state_per_seq);
        for (size_t i = 0; i < state_per_seq; ++i) S[i] = states[r][i];
        for (int h = 0; h < heads; ++h) {
            const int kh = h % key_heads;
            const float* q = &qkv[r * channels + kh * kd];
            const float* key = &qkv[r * channels + q_dim + kh * kd];
            const double decay = std::exp((double)alpha[r * heads + h]);
            const double bt = beta[r * heads + h];
            for (int col = 0; col < vd; ++col) {
                const double v = qkv[r * channels + 2 * q_dim + h * vd + col];
                double ks = 0;
                for (int k = 0; k < kd; ++k) ks += S[((size_t)h * kd + k) * vd + col] * key[k];
                const double delta = (v - decay * ks) * bt;
                double acc = 0;
                for (int k = 0; k < kd; ++k) {
                    double& cell = S[((size_t)h * kd + k) * vd + col];
                    cell = cell * decay + key[k] * delta;
                    acc += cell * q[k];
                }
                ref_out[((size_t)r * heads + h) * vd + col] = (float)(acc * scale);
            }
        }
        for (size_t i = 0; i < state_per_seq; ++i) ref_state[r * state_per_seq + i] = (float)S[i];
    }

    char name[96];
    int bad = 0;
    std::snprintf(name, sizeof name, "gdn out heads=%d kh=%d kd=%d vd=%d b=%d odd=%d",
                  heads, key_heads, kd, vd, batch, (int)c.odd_offsets);
    bad += compare_f32(name, mk.act.data() + a_out, ref_out.data(), out_n, 1e-4f, 1e-4f);
    for (int r = 0; r < batch; ++r) {
        std::snprintf(name, sizeof name, "gdn state row=%d", r);
        bad += compare_f32(name, mk.st.data() + rec[r], ref_state.data() + r * state_per_seq,
                           state_per_seq, 1e-4f, 1e-4f);
    }
    return bad;
}

int main() {
    int bad = 0;
    bad += run_case({48, 16, 128, 128, 3, false}, 1);   // realistic Qwen3.8-27B dims
    bad += run_case({6, 2, 64, 32, 2, false}, 2);       // small case, value_dim < 128
    bad += run_case({48, 16, 128, 128, 3, true}, 3);    // unaligned arena offsets, seq_row0 = 1
    std::puts(bad == 0 ? "PASS gdn" : "FAIL gdn");
    return bad == 0 ? 0 : 1;
}
