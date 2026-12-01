// ROPE op: in-place partial rotary, batch 3 with distinct pasts. Realistic 24 heads x 256 with rot=64,
// plus 4 heads x 256 with rot=64, and a full-width rot=256 case.
#include "mk_test_common.h"

static int run_case(const char* name, int batch, int heads, int width, int rot, const std::vector<int> pasts,
                    unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    const int positions = 16, half = rot / 2;
    std::vector<float> cosv(positions * half), sinv(positions * half);
    for (int p = 0; p < positions; ++p)
        for (int i = 0; i < half; ++i) {
            const float th = ud(gen) * 3.14159f;
            cosv[p * half + i] = std::cos(th);
            sinv[p * half + i] = std::sin(th);
        }
    std::vector<float> x(batch * heads * width);
    for (auto& v : x) v = ud(gen) * 2.0f;

    Mk mk;
    const int64_t cos_off = mk.add_w_f32(cosv), sin_off = mk.add_w_f32(sinv);
    mk.act = x;
    mk.act.resize(x.size() + 16, -7.0f);
    for (int b = 0; b < batch; ++b) mk.seq(0, 0, 0, 0, pasts[b]);
    mk.row({6, 0, cos_off, sin_off, 0, batch, heads, width, rot});
    mk.run();

    std::vector<float> ref = x;
    for (int b = 0; b < batch; ++b)
        for (int h = 0; h < heads; ++h)
            for (int i = 0; i < half; ++i) {
                float* v = &ref[(b * heads + h) * width];
                const int tab = pasts[b] * half + i;
                const float lo = v[i], hi = v[i + half];
                v[i] = lo * cosv[tab] - hi * sinv[tab];
                v[i + half] = lo * sinv[tab] + hi * cosv[tab];
            }
    const int bad = compare_f32(name, mk.act.data(), ref.data(), x.size(), 1e-5f, 1e-5f);
    return bad;
}

int main() {
    int bad = 0;
    bad += run_case("rope 24x256 rot64", 3, 24, 256, 64, {0, 5, 11}, 31);
    bad += run_case("rope 4x256 rot64", 3, 4, 256, 64, {1, 7, 15}, 32);
    bad += run_case("rope 4x256 rot256", 3, 4, 256, 256, {2, 3, 9}, 33);
    std::puts(bad == 0 ? "PASS rope" : "FAIL rope");
    return bad == 0 ? 0 : 1;
}
