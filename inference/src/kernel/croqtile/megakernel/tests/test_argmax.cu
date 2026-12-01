// ARGMAX op: vocab 248320, batch 3 (realistic), plus ties (lowest index wins), a NaN row and an
// inf row (both must write -1), and a small width case.
#include "mk_test_common.h"

static int32_t argmax_ref(const float* x, int width, bool& bad) {
    bad = false;
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int i = 0; i < width; ++i) {
        if (!std::isfinite(x[i])) bad = true;
        if (x[i] > best || (x[i] == best && i < idx)) { best = x[i]; idx = i; }
    }
    return bad ? -1 : idx;
}

static int run_case(const char* name, int batch, int width, const std::vector<float>& x, const std::vector<int32_t>& expect_hint) {
    Mk mk;
    mk.act = x;
    mk.act.resize(x.size() + 16, 0.0f);
    mk.tok.assign(batch + 8, -99);
    mk.row({9, 0, 0, batch, width});
    mk.run();
    int bad = 0;
    for (int r = 0; r < batch; ++r) {
        bool nonfinite = false;
        const int32_t ref = argmax_ref(x.data() + (size_t)r * width, width, nonfinite);
        if (!expect_hint.empty() && expect_hint[r] != ref) { std::printf("  hint mismatch row %d\n", r); ++bad; }
        if (mk.tok[r] != ref) {
            if (bad < 5) std::printf("  %s row %d got=%d ref=%d\n", name, r, mk.tok[r], ref);
            ++bad;
        }
    }
    std::printf("  %s: batch=%d width=%d mismatches=%d\n", name, batch, width, bad);
    return bad;
}

int main() {
    int bad = 0;
    std::mt19937 gen(3);
    std::uniform_real_distribution<float> ud(-10.f, 10.f);
    {
        // Realistic vocab, batch 3, random logits, max placed at known positions.
        const int vocab = 248320, batch = 3;
        std::vector<float> x((size_t)vocab * batch);
        for (auto& v : x) v = ud(gen);
        x[(size_t)0 * vocab + 0] = 50.0f;           // row 0: max at index 0
        x[(size_t)1 * vocab + vocab - 1] = 50.0f;   // row 1: max at last index
        x[(size_t)2 * vocab + 123456] = 50.0f;      // row 2: interior max
        bad += run_case("vocab248320", batch, vocab, x, {});
    }
    {
        // Ties: several equal maxima, lowest index must win (across threads and warps).
        const int vocab = 248320, batch = 3;
        std::vector<float> x((size_t)vocab * batch);
        for (auto& v : x) v = ud(gen);
        const int pos[3][3] = {{5, 77, 200000}, {129, 128, 127}, {248319, 3, 100}};
        for (int r = 0; r < batch; ++r)
            for (int k = 0; k < 3; ++k) x[(size_t)r * vocab + pos[r][k]] = 99.0f;
        bad += run_case("ties", batch, vocab, x, {5, 127, 3});
    }
    {
        // NaN in one row, inf in another, and a -inf row (all finite elsewhere): all -1.
        const int vocab = 248320, batch = 3;
        std::vector<float> x((size_t)vocab * batch);
        for (auto& v : x) v = ud(gen);
        x[(size_t)0 * vocab + 1000] = std::nanf("");
        x[(size_t)1 * vocab + 248000] = INFINITY;
        x[(size_t)2 * vocab + 7] = -INFINITY;
        bad += run_case("nonfinite", batch, vocab, x, {-1, -1, -1});
    }
    {
        // Small width (fewer elements than threads) and the case of all-equal values.
        const int batch = 2, width = 5;
        std::vector<float> x = {1.0f, 3.0f, 3.0f, -2.0f, 0.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f};
        bad += run_case("small_ties", batch, width, x, {1, 0});
    }
    std::puts(bad == 0 ? "PASS argmax" : "FAIL argmax");
    return bad == 0 ? 0 : 1;
}
