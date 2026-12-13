// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Wan-family 3D causal VAE decoder for a single frame.
//
// The checkpoint (Comfy-Org's `qwen_image_vae.safetensors`) is a Wan VAE: `decoder.conv1` is a
// causal 3x3x3 conv, `ResidualBlock`s normalise per channel with an RMS gamma, `middle.1` is a
// single-head spatial attention, and every up-stage is three residual blocks plus an `upsample3d`
// that doubles time with `time_conv` and space with a nearest-2x + 3x3 conv.
//
// Everything here is causal, so frame 0 of the output never sees anything but frame 0 of the input:
// a 3x3x3 kernel collapses to its last temporal tap and `upsample3d` only needs the first half of
// its `time_conv` output (the second half becomes frame 1). That makes the whole decoder 2D.
//
// Names in this file are the checkpoint's, so the channel ladder can be checked against the stored
// shapes instead of being reconstructed from a config that is not in the file.

#include "WanVae.hpp"

#include "Modules/Diffusion/Safetensors.hpp"
#include "Modules/GPU/gpu_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ofc {
namespace wanvae {

namespace {

using gpu::BufRef;
using gpu::G;

[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
uint64_t align256(uint64_t x) { return (x + 255) / 256 * 256; }

BufRef viewBytes(const BufRef& b, uint64_t off, uint64_t size) {
    const uint64_t remain = b.size > off ? b.size - off : 0;
    return BufRef{b.buf, b.offset + off, std::min(size, remain)};
}
BufRef allocN(uint64_t floats) { return G.eng.stepArena().alloc(floats * 4); }
void uploadNow(const BufRef& b, const void* src, uint64_t bytes) { G.eng.uploadNow(b, src, bytes); }
void downloadNow(const BufRef& b, void* dst, uint64_t bytes) { G.eng.downloadNow(b, dst, bytes); }

// ---------------------------------------------------------------- primitives

struct CopyPc {
    uint32_t n, d0, d1, d2, d3;
    uint32_t os0, os1, os2, os3;
    uint32_t ss0, ss1, ss2, ss3;
    uint32_t mode;
    float scale;
};

void copyNd(const BufRef& dst, const BufRef& src, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
            uint32_t os0, uint32_t os1, uint32_t os2, uint32_t os3, uint32_t ss0, uint32_t ss1, uint32_t ss2,
            uint32_t ss3, float scale = 1.0f, uint32_t mode = 0) {
    const uint64_t n = (uint64_t)d0 * d1 * d2 * d3;
    CopyPc pc{(uint32_t)n, d0, d1, d2, d3, os0, os1, os2, os3, ss0, ss1, ss2, ss3, mode, scale};
    G.eng.dispatch("copy_nd", {dst, src}, &pc, ceilDiv((uint32_t)n, 256), 1, 1);
}

// [outer, inner] -> [inner, outer]
BufRef transpose2(const BufRef& x, uint32_t outer, uint32_t inner) {
    BufRef y = allocN((uint64_t)outer * inner);
    // destination index = i0 * outer + i1 (a [inner, outer] tensor), source = i0 + i1 * inner
    copyNd(y, x, inner, outer, 1, 1, outer, 1, 0, 0, 1, inner, 0, 0);
    return y;
}

struct Pg {
    uint32_t M, N, K, mode, sA, sB, sC, batch, lda, ldb, ldc, pad;
};

// C[M,N] = A[M,K] @ B[K,N]
void gemmNn(const BufRef& a, const BufRef& b, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
            uint32_t ldc) {
    Pg pc{M, N, K, 0, 0, 0, 0, 1, 0, 0, ldc, 0};
    G.eng.dispatch("gemm_nn", {a, b, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), 1);
}

// C[M,N] = A[M,K] @ B[N,K]^T
void gemmNt(const BufRef& a, const BufRef& b, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
            uint32_t ldc) {
    Pg pc{M, N, K, 0, 0, 0, 0, 1, 0, 0, ldc, 0};
    G.eng.dispatch("gemm_nt", {a, b, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), 1);
}

void biasAddCh(const BufRef& y, const BufRef& b, uint32_t C, uint32_t P) {
    struct { uint32_t C, P; } pc{C, P};
    G.eng.dispatch("bias_add", {y, b}, &pc, ceilDiv((uint64_t)C * P, 256), 1, 1);
}

// modes used below: 0 = GELU, 1 = sigmoid, 2 = SiLU
void unary(const BufRef& x, const BufRef& y, uint32_t n, uint32_t mode) {
    struct { uint32_t n, mode; } pc{n, mode};
    G.eng.dispatch("unary_fwd", {x, y}, &pc, ceilDiv(n, 256), 1, 1);
}

BufRef silu(const BufRef& x, uint64_t n) {
    BufRef y = allocN(n);
    unary(x, y, (uint32_t)n, 2);
    return y;
}

struct EwPc {
    uint32_t n, d0, d1, d2, d3;
    uint32_t as0, as1, as2, as3;
    uint32_t bs0, bs1, bs2, bs3;
    uint32_t mode;
};

// c[i] = a[i] + b[i] (mode 0); `cols` is the per-row width used for the implied strides.
void addUp(const BufRef& c, const BufRef& a, const BufRef& b, uint32_t rows, uint32_t cols) {
    EwPc pc{(uint32_t)((uint64_t)rows * cols), cols, rows, 1, 1, 1, cols, 0, 0, 1, cols, 0, 0, 0};
    G.eng.dispatch("ew2", {c, a, b}, &pc, ceilDiv((uint64_t)rows * cols, 256), 1, 1);
}

// One 48 MB im2col workspace shared by every convolution (the scratch arena never rewinds).
BufRef colWorkspace(uint64_t bytes) {
    static BufRef buf;
    static uint64_t cap = 0;
    if (bytes > cap) {
        buf = gpu::gScratchAlloc(bytes);
        cap = bytes;
    }
    return buf;
}

BufRef upNearest(const BufRef& x, uint32_t C, uint32_t H, uint32_t W) {
    BufRef y = allocN((uint64_t)C * H * 2 * W * 2);
    struct { uint32_t C, H, W; } pc{C, H, W};
    G.eng.dispatch("upsample2x", {x, y}, &pc, ceilDiv((uint64_t)C * H * 2 * W * 2, 256), 1, 1);
    return y;
}

// ---------------------------------------------------------------- weights

struct Mat {
    BufRef buf{};
    uint32_t rows = 0;  // output channels (or feature count for a 1D tensor)
    uint64_t cols = 0;  // fan-in of one output row (cin * kh * kw, or 1 for a vector)
};

struct Vae {
    Safetensors st;
    std::unordered_map<std::string, Mat> w;

    bool has(const std::string& n) const { return w.count(n) != 0; }
    const Mat& get(const std::string& n) const {
        auto it = w.find(n);
        if (it == w.end()) fail("VAE tensor missing: " + n);
        return it->second;
    }
    // A causal Conv3d is stored [out, in, kT, kh, kw]; a single frame only ever uses the last
    // temporal tap, so every 5D tensor is folded on load and the kernels below are plain 2D.
    uint64_t plannedBytes(const STTensor& t) const {
        const auto& sh = t.shape;
        uint64_t n = st.numel(t);
        if (sh.size() == 5) n /= sh[2];
        return align256(n * 4);
    }
    void loadOne(const std::string& name) {
        const STTensor* t = st.find(name);
        if (!t) fail("VAE tensor missing: " + name);
        std::vector<float> f = st.readF32(name);
        Mat m;
        m.rows = (uint32_t)t->shape[0];
        if (t->shape.size() == 5) {
            const uint32_t out = (uint32_t)t->shape[0], in = (uint32_t)t->shape[1];
            const uint32_t kT = (uint32_t)t->shape[2], kh = (uint32_t)t->shape[3], kw = (uint32_t)t->shape[4];
            const uint32_t tap = kT - 1;  // causal padding puts the live tap last
            std::vector<float> g((size_t)out * in * kh * kw);
            for (uint32_t o = 0; o < out; o++)
                for (uint32_t i = 0; i < in; i++)
                    for (uint32_t y = 0; y < kh; y++)
                        for (uint32_t x = 0; x < kw; x++)
                            g[(((size_t)o * in + i) * kh + y) * kw + x] =
                                f[((((size_t)o * in + i) * kT + tap) * kh + y) * kw + x];
            f = std::move(g);
            m.cols = (uint64_t)in * kh * kw;
        } else if (t->shape.size() == 1) {
            m.cols = 1;
        } else {
            m.cols = f.size() / std::max<uint32_t>(1, m.rows);
        }
        m.buf = gpu::allocParam(align256(f.size() * 4));
        uploadNow(m.buf, f.data(), f.size() * 4);
        w[name] = m;
    }
};

// First `rows` output rows of a weight: a causal time_conv produces 2C channels and a single frame
// keeps the first C (the second half is frame 1). Row-major [out, in], so this is a prefix view.
Mat firstRows(const Mat& m, uint32_t rows) {
    Mat r;
    r.rows = rows;
    r.cols = m.cols;
    r.buf = viewBytes(m.buf, 0, (uint64_t)rows * m.cols * 4);
    return r;
}

// ---------------------------------------------------------------- conv / norm

// y[cout,P] = w[cout, cin*9] * im2col(x), row-banded so the column buffer stays small.
BufRef conv9(const Mat& wm, const Mat& bias, const BufRef& x, uint32_t cin, uint32_t cout, uint32_t H,
             uint32_t W) {
    if (wm.rows != cout || wm.cols != (uint64_t)cin * 9)
        fail("conv9: weight is not (cout, cin*9)");
    const uint32_t P = H * W, K = cin * 9;
    BufRef out = allocN((uint64_t)cout * P);
    const uint64_t kColFloats = 12u * 1024u * 1024u;  // 48 MB of im2col
    const uint32_t rows = (uint32_t)std::max<uint64_t>(1, std::min<uint64_t>(H, kColFloats / (uint64_t)K / W));
    BufRef col = colWorkspace(std::max<uint64_t>(4096, kColFloats * 4));
    for (uint32_t r0 = 0; r0 < H; r0 += rows) {
        const uint32_t rr = std::min(rows, H - r0), np = rr * W;
        struct { uint32_t C, H, W, row0, rows; } pc{cin, H, W, r0, rr};
        BufRef cs{col.buf, col.offset, (uint64_t)K * np * 4};
        G.eng.dispatch("im2col", {x, cs}, &pc, ceilDiv((uint64_t)K * np, 256), 1, 1);
        BufRef os{out.buf, out.offset + (uint64_t)r0 * W * 4, out.size - (uint64_t)r0 * W * 4};
        gemmNn(wm.buf, cs, os, cout, np, K, P);
    }
    biasAddCh(out, bias.buf, cout, P);
    return out;
}

BufRef conv1x1(const Mat& wm, const Mat& bias, const BufRef& x, uint32_t cin, uint32_t cout, uint32_t P) {
    if (wm.rows != cout || wm.cols != cin) fail("conv1x1: weight is not (cout, cin)");
    BufRef out = allocN((uint64_t)cout * P);
    gemmNn(wm.buf, x, out, cout, P, cin, P);
    biasAddCh(out, bias.buf, cout, P);
    return out;
}

// Per-channel RMS over the channel axis at every pixel, i.e. F.normalize(x, dim=1) * sqrt(C) * gamma.
// The conv chain is channel-major ([C, P]) and rmsnorm_fwd normalises along rows of [P, C], so the
// tensor takes one transpose each way.
BufRef rmsCh(const Vae& v, const BufRef& x, uint32_t C, uint32_t P, const std::string& gamma) {
    BufRef xt = transpose2(x, C, P);
    BufRef y = allocN((uint64_t)P * C);
    struct { uint32_t rows, d; float eps; } pc{P, C, 1e-12f};
    G.eng.dispatch("rmsnorm_fwd", {xt, v.get(gamma).buf, y}, &pc, P, 1, 1);
    return transpose2(y, P, C);
}

BufRef resBlock(const Vae& v, const BufRef& x, const std::string& p, uint32_t cin, uint32_t cout, uint32_t H,
                uint32_t W) {
    const uint32_t P = H * W;
    BufRef h = rmsCh(v, x, cin, P, p + ".residual.0.gamma");
    h = silu(h, (uint64_t)cin * P);
    h = conv9(v.get(p + ".residual.2.weight"), v.get(p + ".residual.2.bias"), h, cin, cout, H, W);
    h = rmsCh(v, h, cout, P, p + ".residual.3.gamma");
    h = silu(h, (uint64_t)cout * P);
    h = conv9(v.get(p + ".residual.6.weight"), v.get(p + ".residual.6.bias"), h, cout, cout, H, W);
    // shortcut: an identity when the widths match, otherwise a 1x1 conv
    BufRef sc = x;
    if (cin != cout) {
        if (!v.has(p + ".shortcut.weight")) fail("resBlock: missing shortcut for " + p);
        sc = conv1x1(v.get(p + ".shortcut.weight"), v.get(p + ".shortcut.bias"), x, cin, cout, P);
    }
    BufRef out = allocN((uint64_t)cout * P);
    addUp(out, sc, h, cout, P);
    return out;
}

// Single-head self-attention over the P pixels of one frame (WanVAE's `middle.1`). The full
// [P,P] score matrix would be 1 GB at 1024 px, so queries are walked in blocks.
BufRef attnBlock(const Vae& v, const BufRef& x, const std::string& p, uint32_t C, uint32_t H, uint32_t W) {
    const uint32_t P = H * W;
    BufRef h = rmsCh(v, x, C, P, p + ".norm.gamma");
    BufRef qkv = conv1x1(v.get(p + ".to_qkv.weight"), v.get(p + ".to_qkv.bias"), h, C, 3 * C, P);
    BufRef qt = transpose2(viewBytes(qkv, 0, (uint64_t)C * P * 4), C, P);
    BufRef kt = transpose2(viewBytes(qkv, (uint64_t)C * P * 4, (uint64_t)C * P * 4), C, P);
    BufRef vt = transpose2(viewBytes(qkv, (uint64_t)2 * C * P * 4, (uint64_t)C * P * 4), C, P);
    // softmax(q k^T / sqrt(C)), walked in query blocks so the score matrix never materialises whole
    const float scale = 1.0f / std::sqrt((float)C);
    const uint32_t bq = std::min<uint32_t>(P, std::max<uint32_t>(1, (4u << 20) / (P * 4u)));
    BufRef outT = allocN((uint64_t)P * C);
    for (uint32_t q0 = 0; q0 < P; q0 += bq) {
        const uint32_t qn = std::min(bq, P - q0);
        BufRef qb = viewBytes(qt, (uint64_t)q0 * C * 4, (uint64_t)qn * C * 4);
        BufRef sb = allocN((uint64_t)qn * P);
        gemmNt(qb, kt, sb, qn, P, C, P);
        // softmax_fwd has no scale argument, so 1/sqrt(C) is folded into a scaled copy first
        BufRef sbs = allocN((uint64_t)qn * P);
        copyNd(sbs, sb, (uint32_t)((uint64_t)qn * P), 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, scale);
        BufRef pb = allocN((uint64_t)qn * P);
        struct { uint32_t rows, cols; } sp{qn, P};
        G.eng.dispatch("softmax_fwd", {sbs, pb}, &sp, qn, 1, 1);
        BufRef ob = viewBytes(outT, (uint64_t)q0 * C * 4, (uint64_t)qn * C * 4);
        gemmNn(pb, vt, ob, qn, C, P, C);  // [qn,P] @ [P,C]
    }
    BufRef o = transpose2(outT, P, C);  // back to [C, P]
    o = conv1x1(v.get(p + ".proj.weight"), v.get(p + ".proj.bias"), o, C, C, P);
    BufRef out = allocN((uint64_t)C * P);
    addUp(out, x, o, C, P);
    return out;
}

// One upsample3d: the causal time_conv's first half is a 1x1 conv on frame 0, then nearest-2x and a
// 3x3 conv that halves the channels.
BufRef up3d(const Vae& v, const BufRef& x, const std::string& p, uint32_t C, uint32_t& H, uint32_t& W) {
    Mat half = firstRows(v.get(p + ".time_conv.weight"), C);
    BufRef t = conv1x1(half, v.get(p + ".time_conv.bias"), x, C, C, H * W);
    // the bias has 2C entries; the first half is the one frame 0 uses, which is all bias_add reads
    // from this view
    t = upNearest(t, C, H, W);
    H *= 2;
    W *= 2;
    return conv9(v.get(p + ".resample.1.weight"), v.get(p + ".resample.1.bias"), t, C, C / 2, H, W);
}

BufRef up2d(const Vae& v, const BufRef& x, const std::string& p, uint32_t C, uint32_t& H, uint32_t& W) {
    BufRef t = upNearest(x, C, H, W);
    H *= 2;
    W *= 2;
    return conv9(v.get(p + ".resample.1.weight"), v.get(p + ".resample.1.bias"), t, C, C / 2, H, W);
}

// ---------------------------------------------------------------- stage dumps
struct Dump {
    std::string dir;
    struct Item { std::string tag; BufRef buf; uint64_t floats; };
    std::vector<Item> pending;
    void stage(const std::string& tag, const BufRef& b, uint64_t floats) {
        if (dir.empty()) return;
        BufRef dst = gpu::gScratchAlloc(align256(floats * 4));
        copyNd(dst, b, (uint32_t)floats, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
        pending.push_back({tag, dst, floats});
    }
    void flush() {
        for (auto& it : pending) {
            std::vector<float> v((size_t)it.floats);
            downloadNow(it.buf, v.data(), it.floats * 4);
            const std::string path = dir + "/" + it.tag + ".f32";
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(v.data(), 4, v.size(), f);
                std::fclose(f);
            } else {
                std::fprintf(stderr, "wanvae: cannot write %s\n", path.c_str());
            }
        }
        pending.clear();
    }
};

// The decode chain is a straight line: each stage's result dies the moment the next stage returns,
// but every allocation moves the cursor up. Sliding the live tensor back to the arena base after
// each stage bounds the peak at two stages instead of the sum of all of them (a 256 px decode used
// to walk past 800 MB of arena for ~25 MB of live data).
void compact(BufRef& x) {
    if (x.offset != 0) G.eng.compactStepArena(0, x.offset, x.size);
    x.offset = 0;
}

}  // namespace

bool decode(const std::string& vaePath, const std::string& spvDir, const std::vector<float>& lat, int h,
            int w, float scale, float shift, std::vector<float>& rgb, std::string& err) {
    try {
        if (h <= 0 || w <= 0) fail("VAE decode needs a positive latent grid");
        if (lat.size() != (size_t)16 * h * w) fail("VAE decode: latent is not (16,h,w)");

        Vae v;
        if (!v.st.open(vaePath)) fail("cannot open VAE " + vaePath + ": " + v.st.error());

        // Every decoder tensor plus the 16-channel 1x1 `conv2`; the encoder half is not used.
        std::vector<std::string> names;
        for (const auto& t : v.st.tensors()) {
            if (t.name.rfind("decoder.", 0) == 0 || t.name.rfind("conv2.", 0) == 0) names.push_back(t.name);
        }
        if (names.empty()) fail("VAE file has no decoder tensors: " + vaePath);

        uint64_t pool = 0;
        for (const auto& n : names) pool += v.plannedBytes(*v.st.find(n));

        G.paramBytes = pool;
        G.allocGradArena = false;
        G.stepBytes = (uint64_t)(std::getenv("WANVAE_STEP_MB") ? std::atoi(std::getenv("WANVAE_STEP_MB")) : 1024) << 20;
        // the im2col workspace (48 MB) plus, when WANVAE_DUMP is on, one staging copy per stage
        G.scratchBytes = (uint64_t)(std::getenv("WANVAE_SCRATCH_MB") ? std::atoi(std::getenv("WANVAE_SCRATCH_MB")) : 320) << 20;
        gpu::gInit(spvDir);
        for (const auto& n : names) v.loadOne(n);

        Dump dump;
        if (const char* d = std::getenv("WANVAE_DUMP")) {
            dump.dir = d;
            std::error_code ec;
            std::filesystem::create_directories(dump.dir, ec);  // a dump into a missing dir writes nothing
        }

        // x = lat / scale + shift (Wan21 latent normalisation)
        std::vector<float> x0((size_t)16 * h * w);
        for (size_t k = 0; k < x0.size(); k++) x0[k] = lat[k] / scale + shift;

        G.eng.beginStep();
        uint32_t H = (uint32_t)h, W = (uint32_t)w;
        BufRef x = allocN((uint64_t)16 * H * W);
        uploadNow(x, x0.data(), x0.size() * 4);
        dump.stage("00_latent", x, (uint64_t)16 * H * W);

        x = conv1x1(v.get("conv2.weight"), v.get("conv2.bias"), x, 16, 16, H * W);
        compact(x);
        x = conv9(v.get("decoder.conv1.weight"), v.get("decoder.conv1.bias"), x, 16, 384, H, W);
        compact(x);
        dump.stage("01_conv1", x, (uint64_t)384 * H * W);

        x = resBlock(v, x, "decoder.middle.0", 384, 384, H, W);
        compact(x);
        dump.stage("02_mid_res0", x, (uint64_t)384 * H * W);
        x = attnBlock(v, x, "decoder.middle.1", 384, H, W);
        compact(x);
        dump.stage("03_mid_attn", x, (uint64_t)384 * H * W);
        x = resBlock(v, x, "decoder.middle.2", 384, 384, H, W);
        compact(x);
        dump.stage("04_mid_res1", x, (uint64_t)384 * H * W);

        // The channel ladder is dictated by the stored shapes: 384, then an upsample3d to 192 whose
        // first block widens back to 384, then 192, then 96. Reading it off the checkpoint beats
        // reconstructing it from `dim_mult`.
        char tag[64];
        uint32_t C = 384;
        // stage 0: three residual blocks at 384, then upsample3d(384) -> 192
        for (int i = 0; i < 3; i++) {
            char p[96];
            std::snprintf(p, sizeof p, "decoder.upsamples.%d", i);
            x = resBlock(v, x, p, C, C, H, W);
            compact(x);
            std::snprintf(tag, sizeof tag, "10_up%d", i);
            dump.stage(tag, x, (uint64_t)C * H * W);
        }
        x = up3d(v, x, "decoder.upsamples.3", C, H, W);
        compact(x);
        dump.stage("11_up3", x, (uint64_t)192 * H * W);
        // stage 1: 192 -> 384, two blocks at 384, then upsample3d(384) -> 192
        x = resBlock(v, x, "decoder.upsamples.4", 192, 384, H, W);
        compact(x);
        dump.stage("12_up4", x, (uint64_t)384 * H * W);
        x = resBlock(v, x, "decoder.upsamples.5", 384, 384, H, W);
        compact(x);
        x = resBlock(v, x, "decoder.upsamples.6", 384, 384, H, W);
        compact(x);
        x = up3d(v, x, "decoder.upsamples.7", 384, H, W);
        compact(x);
        dump.stage("13_up7", x, (uint64_t)192 * H * W);
        // stage 2: three blocks at 192, then upsample2d(192) -> 96
        x = resBlock(v, x, "decoder.upsamples.8", 192, 192, H, W);
        compact(x);
        x = resBlock(v, x, "decoder.upsamples.9", 192, 192, H, W);
        compact(x);
        x = resBlock(v, x, "decoder.upsamples.10", 192, 192, H, W);
        compact(x);
        x = up2d(v, x, "decoder.upsamples.11", 192, H, W);
        compact(x);
        dump.stage("14_up11", x, (uint64_t)96 * H * W);
        // stage 3: three blocks at 96
        x = resBlock(v, x, "decoder.upsamples.12", 96, 96, H, W);
        compact(x);
        x = resBlock(v, x, "decoder.upsamples.13", 96, 96, H, W);
        compact(x);
        x = resBlock(v, x, "decoder.upsamples.14", 96, 96, H, W);
        compact(x);
        dump.stage("15_up14", x, (uint64_t)96 * H * W);

        // head: RMS(96) -> SiLU -> conv3x3 to 3 channels
        x = rmsCh(v, x, 96, H * W, "decoder.head.0.gamma");
        compact(x);
        x = silu(x, (uint64_t)96 * H * W);
        compact(x);
        x = conv9(v.get("decoder.head.2.weight"), v.get("decoder.head.2.bias"), x, 96, 3, H, W);
        compact(x);
        dump.stage("16_rgb", x, (uint64_t)3 * H * W);

        G.eng.endStep();
        G.eng.waitStep();
        dump.flush();

        rgb.assign((size_t)3 * H * W, 0.0f);
        const uint32_t rowFloats = 3 * W;
        const uint32_t rowsPerChunk = std::max<uint32_t>(1, (1u << 20) / (rowFloats * 4));
        for (uint32_t y = 0; y < H; y += rowsPerChunk) {
            const uint32_t rows = std::min(rowsPerChunk, H - y);
            G.eng.downloadNow(x, rgb.data() + (size_t)y * rowFloats, (uint64_t)rows * rowFloats * 4,
                              (uint64_t)y * rowFloats * 4);
        }
        gpu::gShutdown();
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        try {
            gpu::gShutdown();
        } catch (...) {
        }
        return false;
    }
}

}  // namespace wanvae
}  // namespace ofc
