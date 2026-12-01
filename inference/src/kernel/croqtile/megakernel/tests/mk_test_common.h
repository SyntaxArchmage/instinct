// Shared host harness for the standalone megakernel op tests. The generated
// kernel is included by the test TU (MK_GENERATED). One Mk object owns the host
// mirrors of every arena; run() uploads them, launches the cooperative kernel
// over the current program, and downloads the arenas back for comparison.
#pragma once
#include MK_GENERATED
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <vector>

struct Mk {
    std::vector<uint8_t> w;
    std::vector<float> act, st;
    std::vector<int8_t> q8;
    std::vector<int32_t> tok;
    std::vector<int64_t> prog, seqs;
    float kernel_ms = 0;   // device time of the last run() launch, measured with events

    // Appends bytes to the weight arena, aligned to `align`, and returns the byte offset.
    int64_t add_w(const void* data, size_t bytes, size_t align = 256) {
        const size_t off = (w.size() + align - 1) / align * align;
        w.resize(off + bytes);
        if (data) std::memcpy(w.data() + off, data, bytes);
        return (int64_t)off;
    }
    int64_t add_w_f32(const std::vector<float>& v) { return add_w(v.data(), v.size() * 4); }
    // One program row: fields are p0=op, p1... (padded to 32).
    void row(std::initializer_list<int64_t> f) {
        size_t base = prog.size();
        prog.resize(base + 32, 0);
        size_t i = 0;
        for (int64_t v : f) prog[base + i++] = v;
    }
    void seq(int64_t k, int64_t v, int64_t window, int64_t rec, int64_t past) {
        for (int64_t x : {k, v, window, rec, past}) seqs.push_back(x);
        for (int i = 5; i < 8; ++i) seqs.push_back(0);
    }

    void run() {
        if (seqs.empty()) seq(0, 0, 0, 0, 0);
        auto pad = [](auto& v, size_t n) { if (v.size() < n) v.resize(n); };
        pad(w, 256); pad(act, 64); pad(st, 64); pad(q8, 64); pad(tok, 64);
        w.resize((w.size() + 255) / 256 * 256);
        uint8_t* dw; float *dact, *dst; int8_t* dq8; int32_t* dtok; int64_t *dprog, *dseqs;
        cudaMalloc(&dw, w.size()); cudaMalloc(&dact, act.size() * 4); cudaMalloc(&dst, st.size() * 4);
        cudaMalloc(&dq8, q8.size()); cudaMalloc(&dtok, tok.size() * 4);
        cudaMalloc(&dprog, prog.size() * 8); cudaMalloc(&dseqs, seqs.size() * 8);
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dact, act.data(), act.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dst, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dq8, q8.data(), q8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dprog, prog.data(), prog.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dseqs, seqs.data(), seqs.size() * 8, cudaMemcpyHostToDevice);
        MkArgs a{};
        a.prog = dprog; a.seqs = dseqs; a.wb = dw; a.wh = (f16*)dw; a.wf = (float*)dw;
        a.act = dact; a.q8 = (signed char*)dq8; a.st = dst; a.tok = (int*)dtok;
        a.AN = (unsigned)act.size(); a.NI = (unsigned)(prog.size() / 32); a.NS = (unsigned)(seqs.size() / 8);
        a.QN = (unsigned)q8.size(); a.SN = (unsigned)st.size(); a.TN = (unsigned)tok.size();
        a.WB = (unsigned)w.size(); a.WF = (unsigned)(w.size() / 4); a.WH = (unsigned)(w.size() / 2);
        cudaEvent_t t0, t1;
        cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        const cudaError_t err = megakernel_launch(a);
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&kernel_ms, t0, t1);
        cudaEventDestroy(t0); cudaEventDestroy(t1);
        if (err != cudaSuccess) { std::printf("launch failed: %s\n", cudaGetErrorString(err)); std::exit(2); }
        cudaDeviceSynchronize();
        cudaMemcpy(act.data(), dact, act.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(st.data(), dst, st.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(q8.data(), dq8, q8.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(tok.data(), dtok, tok.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw); cudaFree(dact); cudaFree(dst); cudaFree(dq8); cudaFree(dtok);
        cudaFree(dprog); cudaFree(dseqs);
    }
};

// Compares `n` floats, tolerance atol + rtol*|ref|. Returns mismatch count.
inline int compare_f32(const char* what, const float* got, const float* ref, size_t n,
                       float atol = 1e-4f, float rtol = 1e-4f) {
    int bad = 0;
    double max_abs = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double)got[i] - ref[i]);
        max_abs = d > max_abs ? d : max_abs;
        if (!(d <= atol + rtol * std::fabs((double)ref[i])) || !std::isfinite(got[i])) {
            if (bad < 5) std::printf("  mismatch %s[%zu] got=%g ref=%g\n", what, i, got[i], ref[i]);
            ++bad;
        }
    }
    std::printf("  %s: n=%zu max_abs=%g mismatches=%d\n", what, n, max_abs, bad);
    return bad;
}
inline float h2f(uint16_t bits) { __half h; std::memcpy(&h, &bits, 2); return __half2float(h); }
inline uint16_t f2h(float v) { __half h = __float2half(v); uint16_t b; std::memcpy(&b, &h, 2); return b; }

// Reference math shared by the op tests (the README pins these down).
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
// Host copy of the activation quantization rule: per 32-value block scale = max/127, round half to even.
inline void quantize_host(const std::vector<float>& x, std::vector<int8_t>& q, std::vector<float>& scales) {
    const size_t blocks = x.size() / 32;
    q.resize(x.size()); scales.resize(blocks);
    for (size_t b = 0; b < blocks; ++b) {
        float mx = 0;
        for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(x[b * 32 + i]));
        const float scale = mx / 127.0f, inv = scale > 0 ? 1.0f / scale : 0.0f;
        scales[b] = scale;
        for (int i = 0; i < 32; ++i) q[b * 32 + i] = (int8_t)std::nearbyint(x[b * 32 + i] * inv);
    }
}
