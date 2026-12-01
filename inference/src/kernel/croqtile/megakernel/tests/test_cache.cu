// CACHE op: append K and V rows at position past of each sequence's cache. Batch 3, width 1024,
// distinct pasts. Checks the written position and that every other cache position is untouched.
#include "mk_test_common.h"

int main() {
    const int batch = 3, width = 1024, positions = 12;
    const int pasts[batch] = {0, 4, 11};
    std::mt19937 gen(41);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> k(batch * width), v(batch * width);
    for (auto& e : k) e = ud(gen);
    for (auto& e : v) e = ud(gen);

    Mk mk;
    // st layout: per sequence, K cache then V cache, each [positions][width].
    const int64_t cache_f = (int64_t)positions * width;
    const int64_t seq_stride = 2 * cache_f;
    mk.st.resize(batch * seq_stride + 16);
    for (size_t i = 0; i < mk.st.size(); ++i) mk.st[i] = -3.0f;
    mk.act.assign(2 * batch * width + 16, 0.0f);
    std::copy(k.begin(), k.end(), mk.act.begin());
    std::copy(v.begin(), v.end(), mk.act.begin() + batch * width);
    for (int b = 0; b < batch; ++b) mk.seq(b * seq_stride, b * seq_stride + cache_f, 0, 0, pasts[b]);
    mk.row({7, 0, batch * width, 0, batch, width});
    mk.run();

    std::vector<float> ref = std::vector<float>(mk.st.size(), -3.0f);
    for (int b = 0; b < batch; ++b)
        for (int c = 0; c < width; ++c) {
            ref[b * seq_stride + pasts[b] * width + c] = k[b * width + c];
            ref[b * seq_stride + cache_f + pasts[b] * width + c] = v[b * width + c];
        }
    const int bad = compare_f32("cache (all st, untouched = -3)", mk.st.data(), ref.data(), mk.st.size(), 0, 0);
    std::puts(bad == 0 ? "PASS cache" : "FAIL cache");
    return bad == 0 ? 0 : 1;
}
