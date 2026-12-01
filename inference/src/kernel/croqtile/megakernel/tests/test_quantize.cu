// QUANT op: bitwise check of q8 (natural order) and scales against a host reference that uses
// std::nearbyint on the f32 product. Cases: exact ties, near-ties whose f32 product is a tie while
// the exact product is not (FMA contraction would differ), an all-zero block, a block with one huge
// value, random blocks, and the realistic size 3*5120.
#include "mk_test_common.h"

static void quant_ref(const std::vector<float>& x, std::vector<int8_t>& q, std::vector<float>& sc) {
    const size_t blocks = x.size() / 32;
    q.assign(x.size(), 0);
    sc.assign(blocks, 0.0f);
    for (size_t b = 0; b < blocks; ++b) {
        float mx = 0.0f;
        for (int i = 0; i < 32; ++i) { const float a = std::fabs(x[b * 32 + i]); if (a > mx) mx = a; }
        const float scale = mx / 127.0f;
        const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
        sc[b] = scale;
        for (int i = 0; i < 32; ++i) {
            const float p = x[b * 32 + i] * inv;
            q[b * 32 + i] = (int8_t)(int)std::nearbyint(p);
        }
    }
}

// Finds f32 x near (k+0.5)/inv such that the f32 product x*inv is exactly k+0.5 while the exact
// product differs from k+0.5: a tie that only the f32 rounding of the product creates.
static bool near_tie(float inv, int k, float& out) {
    const float target = (float)k + 0.5f;
    float x0 = target / inv;
    for (int s = -64; s <= 64; ++s) {
        float x = x0;
        for (int j = 0; j < std::abs(s); ++j) x = std::nextafter(x, s > 0 ? INFINITY : -INFINITY);
        const float p = x * inv;
        const double exact = (double)x * (double)inv;
        if (p == target && exact != (double)target) { out = x; return true; }
    }
    return false;
}

static int run_quant(const char* name, const std::vector<float>& x) {
    Mk mk;
    const int64_t n = (int64_t)x.size();
    mk.act.assign(n + n / 32 + 16, 0.0f);  // x at [0, n), scales at [n, n + n/32)
    std::copy(x.begin(), x.end(), mk.act.begin());
    mk.q8.assign(n + 64, 0);
    const int64_t s_off = n;
    mk.row({2, 0, 0, s_off, n});
    mk.run();
    std::vector<int8_t> q;
    std::vector<float> sc;
    quant_ref(x, q, sc);
    int bad = 0;
    for (int64_t i = 0; i < n; ++i)
        if (mk.q8[i] != q[i]) { if (bad < 5) std::printf("  q8[%lld] got=%d ref=%d x=%.9g\n", (long long)i, mk.q8[i], q[i], x[i]); ++bad; }
    for (size_t b = 0; b < sc.size(); ++b) {
        if (std::memcmp(&mk.act[s_off + b], &sc[b], 4) != 0) { if (bad < 5) std::printf("  scale[%zu] got=%.9g ref=%.9g\n", b, mk.act[s_off + b], sc[b]); ++bad; }
    }
    std::printf("  %s: elements=%lld mismatches=%d\n", name, (long long)n, bad);
    return bad;
}

int main() {
    std::mt19937 gen(11);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    int bad = 0;
    {  // realistic size, random
        std::vector<float> x(3 * 5120);
        for (auto& v : x) v = ud(gen) * 4.0f;
        bad += run_quant("random3x5120", x);
    }
    {  // exact ties: max 127 gives scale 1 and inv 1, others are k+0.5 exactly
        std::vector<float> x(32 * 64);
        for (int b = 0; b < 64; ++b) {
            for (int i = 0; i < 32; ++i) x[b * 32 + i] = (float)((int)(gen() % 254) - 127) + 0.5f;
            x[b * 32] = 127.0f;
        }
        bad += run_quant("exact_ties_scale1", x);
    }
    {  // exact ties with a power-of-two scale: max 63.5 gives inv 2
        std::vector<float> x(32 * 64);
        for (int b = 0; b < 64; ++b) {
            for (int i = 0; i < 32; ++i) x[b * 32 + i] = (float)((int)(gen() % 127) - 63) + 0.25f;
            x[b * 32] = 63.5f * (b % 2 ? -1.0f : 1.0f);
        }
        bad += run_quant("exact_ties_scale_half", x);
    }
    {  // near ties: f32 product is exactly k+0.5 but the exact product is not
        std::vector<float> x(32 * 96);
        int found = 0;
        for (int b = 0; b < 96; ++b) {
            const float M = 1000.0f;  // block max, so scale = M/127 and inv = 1/scale in f32
            const float scale = M / 127.0f, inv = 1.0f / scale;
            x[b * 32] = M;
            for (int i = 1; i < 32; ++i) {
                const int k = (int)(gen() % 1600) - 800;
                float v = 0.0f;
                if (near_tie(inv, k, v)) { ++found; } else { v = (float)k + 0.5f; }
                x[b * 32 + i] = v;
            }
        }
        std::printf("  near-tie candidates found: %d\n", found);
        bad += run_quant("near_ties", x);
    }
    {  // all-zero block next to random blocks, plus a block with one huge value
        std::vector<float> x(32 * 40);
        for (auto& v : x) v = ud(gen) * 3.0f;
        for (int i = 0; i < 32; ++i) x[i] = 0.0f;            // block 0: all zero
        x[32 * 5 + 17] = 3.0e38f;                            // block 5: one huge value
        x[32 * 6 + 3] = -2.0e-38f;                           // block 6: denormal-scale magnitudes
        bad += run_quant("zero_huge_mix", x);
    }
    {  // random blocks, broad magnitudes
        std::vector<float> x(32 * 300);
        std::uniform_real_distribution<float> mag(-1.0f, 1.0f);
        for (int b = 0; b < 300; ++b) {
            const float s = std::pow(10.0f, (float)(gen() % 9) - 4.0f);
            for (int i = 0; i < 32; ++i) x[b * 32 + i] = mag(gen) * s;
        }
        bad += run_quant("random_blocks", x);
    }
    std::puts(bad == 0 ? "PASS quantize" : "FAIL quantize");
    return bad == 0 ? 0 : 1;
}
