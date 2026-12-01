#include "mk_test_common.h"

int main() {
    const int vocab = 50, width = 160, units = width / 32, batch = 3;
    std::mt19937 gen(1);
    std::vector<uint8_t> table(vocab * units * 18);
    for (int b = 0; b < vocab * units; ++b) {
        uint8_t* blk = table.data() + b * 18;
        const uint16_t d = f2h(0.01f + 0.001f * (gen() % 50));
        std::memcpy(blk, &d, 2);
        for (int i = 0; i < 16; ++i) blk[2 + i] = (uint8_t)(gen() & 255);
    }
    Mk mk;
    const int64_t w_off = mk.add_w(table.data(), table.size());
    mk.tok = {7, 0, 49};
    mk.act.assign(batch * width + 16, -1.0f);
    mk.row({0, w_off, 0, 0, batch, width});
    mk.run();
    std::vector<float> ref(batch * width);
    for (int r = 0; r < batch; ++r)
        for (int u = 0; u < units; ++u) {
            const uint8_t* blk = table.data() + ((size_t)mk.tok[r] * units + u) * 18;
            uint16_t db; std::memcpy(&db, blk, 2);
            const float d = h2f(db);
            for (int l = 0; l < 32; ++l) {
                const int byte = blk[2 + (l & 15)];
                const int q = l < 16 ? (byte & 15) : (byte >> 4);
                ref[r * width + u * 32 + l] = d * (float)(q - 8);
            }
        }
    const int bad = compare_f32("embed", mk.act.data(), ref.data(), ref.size(), 0, 0);
    std::puts(bad == 0 ? "PASS embed" : "FAIL embed");
    return bad == 0 ? 0 : 1;
}
