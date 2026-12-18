// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// FLUX.2 VAE decoder (AutoencoderKLFlux2) reduced to the MOSS-Image decode path:
//   z = lat * sqrt(bn.var + 1e-4) + bn.mean
//   z = pixel_unshuffle_2x2(z)              (128, h, w) -> (32, 2h, 2w)
//   z = post_quant_conv(z)                  (1x1 conv, 32 -> 32)
//   z = decoder(z)                          conv_in 32->384, mid res/attn/res, 4 up blocks
//                                           (3 resnets each; 3 nearest-2x + 3x3 conv), head 96->3
// Mirrors diffusers v0.38 AutoencoderKLFlux2 / Decoder / UNetMidBlock2D / ResnetBlock2D.
#include "Flux2Vae.hpp"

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
namespace flux2vae {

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

BufRef transpose2(const BufRef& x, uint32_t outer, uint32_t inner) {
    BufRef y = allocN((uint64_t)outer * inner);
    copyNd(y, x, inner, outer, 1, 1, outer, 1, 0, 0, 1, inner, 0, 0);
    return y;
}

struct Pg {
    uint32_t M, N, K, mode, sA, sB, sC, batch, lda, ldb, ldc, pad;
};

void gemmNn(const BufRef& a, const BufRef& b, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
            uint32_t ldc) {
    Pg pc{M, N, K, 0, 0, 0, 0, 1, 0, 0, ldc, 0};
    G.eng.dispatch("gemm_nn", {a, b, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), 1);
}

void gemmNt(const BufRef& a, const BufRef& b, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
            uint32_t ldc) {
    Pg pc{M, N, K, 0, 0, 0, 0, 1, 0, 0, ldc, 0};
    G.eng.dispatch("gemm_nt", {a, b, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), 1);
}

void biasAddCh(const BufRef& y, const BufRef& b, uint32_t C, uint32_t P) {
    struct { uint32_t C, P; } pc{C, P};
    G.eng.dispatch("bias_add", {y, b}, &pc, ceilDiv((uint64_t)C * P, 256), 1, 1);
}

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

void addUp(const BufRef& c, const BufRef& a, const BufRef& b, uint32_t rows, uint32_t cols) {
    EwPc pc{(uint32_t)((uint64_t)rows * cols), cols, rows, 1, 1, 1, cols, 0, 0, 1, cols, 0, 0, 0};
    G.eng.dispatch("ew2", {c, a, b}, &pc, ceilDiv((uint64_t)rows * cols, 256), 1, 1);
}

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

struct Mat {
    BufRef buf{};
    uint32_t rows = 0;
    uint64_t cols = 0;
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
    uint64_t plannedBytes(const STTensor& t) const { return align256(st.numel(t) * 4); }
    void loadOne(const std::string& name) {
        const STTensor* t = st.find(name);
        if (!t) fail("VAE tensor missing: " + name);
        std::vector<float> f = st.readF32(name);
        Mat m;
        m.rows = (uint32_t)t->shape[0];
        m.cols = t->shape.size() == 1 ? 1 : f.size() / std::max<uint32_t>(1, m.rows);
        m.buf = gpu::allocParam(align256(f.size() * 4));
        uploadNow(m.buf, f.data(), f.size() * 4);
        w[name] = m;
    }
};

// GroupNorm over [C, P] with optional fused SiLU (act = 1).
void groupNorm(const Vae& v, const BufRef& x, const std::string& prefix, const BufRef& y, uint32_t C,
               uint32_t P, uint32_t groups, float eps, uint32_t act) {
    struct PC { uint32_t C, P, G; float eps; uint32_t act; } pc{C, P, groups, eps, act};
    G.eng.dispatch("groupnorm", {x, v.get(prefix + ".weight").buf, v.get(prefix + ".bias").buf, y}, &pc, groups, 1, 1);
}

BufRef groupNorm(const Vae& v, const BufRef& x, const std::string& prefix, uint32_t C, uint32_t P,
                 uint32_t act) {
    BufRef y = allocN((uint64_t)C * P);
    groupNorm(v, x, prefix, y, C, P, 32, 1e-6f, act);
    return y;
}

BufRef conv9(const Mat& wm, const Mat& bias, const BufRef& x, uint32_t cin, uint32_t cout, uint32_t H,
             uint32_t W) {
    if (wm.rows != cout || wm.cols != (uint64_t)cin * 9) fail("conv9: weight is not (cout, cin*9)");
    const uint32_t P = H * W, K = cin * 9;
    BufRef out = allocN((uint64_t)cout * P);
    const uint64_t kColFloats = 12u * 1024u * 1024u;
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
            if (FILE* f = std::fopen((dir + "/" + it.tag + ".f32").c_str(), "wb")) {
                std::fwrite(v.data(), 4, v.size(), f);
                std::fclose(f);
            }
        }
        pending.clear();
    }
};

BufRef resBlock(const Vae& v, const BufRef& x, const std::string& p, uint32_t cin, uint32_t cout, uint32_t H,
                uint32_t W) {
    const uint32_t P = H * W;
    BufRef h = groupNorm(v, x, p + ".norm1", cin, P, 1);
    h = conv9(v.get(p + ".conv1.weight"), v.get(p + ".conv1.bias"), h, cin, cout, H, W);
    h = groupNorm(v, h, p + ".norm2", cout, P, 1);
    h = conv9(v.get(p + ".conv2.weight"), v.get(p + ".conv2.bias"), h, cout, cout, H, W);
    BufRef sc = x;
    if (cin != cout) sc = conv1x1(v.get(p + ".conv_shortcut.weight"), v.get(p + ".conv_shortcut.bias"), x, cin, cout, P);
    BufRef out = allocN((uint64_t)cout * P);
    addUp(out, sc, h, cout, P);
    return out;
}

// Single-head spatial self-attention (384-dim, GroupNorm + to_q/k/v/to_out). Queries are walked
// in blocks so the [P,P] score matrix never materialises whole.
BufRef attnMid(const Vae& v, const BufRef& x, const std::string& p, uint32_t C, uint32_t H, uint32_t W) {
    const uint32_t P = H * W;
    BufRef h = groupNorm(v, x, p + ".group_norm", C, P, 0);
    BufRef q = conv1x1(v.get(p + ".to_q.weight"), v.get(p + ".to_q.bias"), h, C, C, P);
    BufRef k = conv1x1(v.get(p + ".to_k.weight"), v.get(p + ".to_k.bias"), h, C, C, P);
    BufRef vv = conv1x1(v.get(p + ".to_v.weight"), v.get(p + ".to_v.bias"), h, C, C, P);
    BufRef qt = transpose2(q, C, P);
    BufRef kt = transpose2(k, C, P);
    BufRef vt = transpose2(vv, C, P);
    const float scale = 1.0f / std::sqrt((float)C);
    const uint32_t bq = std::min<uint32_t>(P, std::max<uint32_t>(1, (4u << 20) / (P * 4u)));
    BufRef outT = allocN((uint64_t)P * C);
    for (uint32_t q0 = 0; q0 < P; q0 += bq) {
        const uint32_t qn = std::min(bq, P - q0);
        BufRef qb = viewBytes(qt, (uint64_t)q0 * C * 4, (uint64_t)qn * C * 4);
        BufRef sb = allocN((uint64_t)qn * P);
        gemmNt(qb, kt, sb, qn, P, C, P);
        BufRef sbs = allocN((uint64_t)qn * P);
        copyNd(sbs, sb, (uint32_t)((uint64_t)qn * P), 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, scale);
        BufRef pb = allocN((uint64_t)qn * P);
        struct { uint32_t rows, cols; } sp{qn, P};
        G.eng.dispatch("softmax_fwd", {sbs, pb}, &sp, qn, 1, 1);
        BufRef ob = viewBytes(outT, (uint64_t)q0 * C * 4, (uint64_t)qn * C * 4);
        gemmNn(pb, vt, ob, qn, C, P, C);
    }
    BufRef o = transpose2(outT, P, C);
    o = conv1x1(v.get(p + ".to_out.0.weight"), v.get(p + ".to_out.0.bias"), o, C, C, P);
    BufRef out = allocN((uint64_t)C * P);
    addUp(out, x, o, C, P);
    return out;
}

BufRef up2d(const Vae& v, const BufRef& x, const std::string& p, uint32_t C, uint32_t& H, uint32_t& W) {
    BufRef t = upNearest(x, C, H, W);
    H *= 2;
    W *= 2;
    return conv9(v.get(p + ".conv.weight"), v.get(p + ".conv.bias"), t, C, C, H, W);
}

void compact(BufRef& x) {
    if (x.offset != 0) G.eng.compactStepArena(0, x.offset, x.size);
    x.offset = 0;
}

}  // namespace

bool decode(const std::string& vaePath, const std::string& spvDir, const std::vector<float>& lat, int h,
            int w, std::vector<float>& rgb, std::string& err) {
    try {
        if (h <= 0 || w <= 0) fail("VAE decode needs a positive latent grid");
        if (lat.size() != (size_t)128 * h * w) fail("FLUX.2 VAE decode: latent is not (128,h,w)");

        Vae v;
        if (!v.st.open(vaePath)) fail("cannot open VAE " + vaePath + ": " + v.st.error());
        std::vector<std::string> names;
        for (const auto& t : v.st.tensors()) {
            if (t.name.rfind("decoder.", 0) == 0 || t.name.rfind("post_quant_conv.", 0) == 0) names.push_back(t.name);
        }
        if (names.empty()) fail("VAE file has no decoder tensors: " + vaePath);
        uint64_t pool = 0;
        for (const auto& n : names) pool += v.plannedBytes(*v.st.find(n));

        G.paramBytes = pool;
        G.allocGradArena = false;
        // 1024 MiB is enough at 512². At 1024x576 the decoder peaks around 1.8 GiB and some
        // in-place moves bounce through a second copy, so leave ~4 GiB. FLUX2VAE_STEP_MB overrides.
        G.stepBytes = (uint64_t)(std::getenv("FLUX2VAE_STEP_MB") ? std::atoi(std::getenv("FLUX2VAE_STEP_MB")) : 4096) << 20;
        G.scratchBytes = 128ull << 20;
        gpu::gInit(spvDir);
        for (const auto& n : names) v.loadOne(n);

        std::vector<float> bnMean = v.st.readF32("bn.running_mean");
        std::vector<float> bnVar = v.st.readF32("bn.running_var");
        if (bnMean.size() != 128 || bnVar.size() != 128) fail("bn.running_mean/var are not 128 wide");

        Dump dump;
        if (const char* d = std::getenv("FLUX2VAE_DUMP")) {
            dump.dir = d;
            std::error_code ec;
            std::filesystem::create_directories(dump.dir, ec);
        }

        // BatchNorm un-normalisation, then 2x2 pixel-unshuffle: (128,h,w) -> (32,2h,2w)
        const uint32_t h2 = (uint32_t)h * 2, w2 = (uint32_t)w * 2;
        std::vector<float> zn((size_t)128 * h * w), zu((size_t)32 * h2 * w2);
        for (uint32_t c = 0; c < 128; c++) {
            const float sc = std::sqrt(bnVar[c] + 1e-4f), sh = bnMean[c];
            for (uint32_t p = 0; p < (uint32_t)(h * w); p++) zn[(size_t)c * h * w + p] = lat[(size_t)c * h * w + p] * sc + sh;
        }
        for (uint32_t co = 0; co < 32; co++)
            for (uint32_t y = 0; y < (uint32_t)h; y++)
                for (uint32_t x = 0; x < (uint32_t)w; x++)
                    for (uint32_t r = 0; r < 2; r++)
                        for (uint32_t s = 0; s < 2; s++)
                            zu[((size_t)co * h2 + (2 * y + r)) * w2 + (2 * x + s)] =
                                zn[((size_t)(co * 4 + r * 2 + s) * h + y) * w + x];

        G.eng.beginStep();
        uint32_t H = h2, W = w2;
        BufRef x = allocN((uint64_t)32 * H * W);
        uploadNow(x, zu.data(), zu.size() * 4);
        dump.stage("01_unshuf", x, (uint64_t)32 * H * W);
        x = conv1x1(v.get("post_quant_conv.weight"), v.get("post_quant_conv.bias"), x, 32, 32, H * W);
        compact(x);
        dump.stage("02_postq", x, (uint64_t)32 * H * W);
        x = conv9(v.get("decoder.conv_in.weight"), v.get("decoder.conv_in.bias"), x, 32, 384, H, W);
        compact(x);
        dump.stage("03_convin", x, (uint64_t)384 * H * W);

        x = resBlock(v, x, "decoder.mid_block.resnets.0", 384, 384, H, W);
        compact(x);
        dump.stage("04_mid0", x, (uint64_t)384 * H * W);
        x = attnMid(v, x, "decoder.mid_block.attentions.0", 384, H, W);
        compact(x);
        dump.stage("05_midattn", x, (uint64_t)384 * H * W);
        x = resBlock(v, x, "decoder.mid_block.resnets.1", 384, 384, H, W);
        compact(x);
        dump.stage("06_mid1", x, (uint64_t)384 * H * W);

        // up blocks: channels 384,384,192,96; three resnets each; upsamplers on blocks 0..2
        const uint32_t chans[4] = {384, 384, 192, 96};
        for (int b = 0; b < 4; b++) {
            const uint32_t co = chans[b];
            for (int r = 0; r < 3; r++) {
                const uint32_t ci = (r == 0 && b > 0) ? chans[b - 1] : co;
                char p[96];
                std::snprintf(p, sizeof p, "decoder.up_blocks.%d.resnets.%d", b, r);
                x = resBlock(v, x, p, ci, co, H, W);
                compact(x);
            }
            if (b < 3) {
                char p[96];
                std::snprintf(p, sizeof p, "decoder.up_blocks.%d.upsamplers.0", b);
                x = up2d(v, x, p, co, H, W);
                compact(x);
            }
            char tag[32];
            std::snprintf(tag, sizeof tag, "1%d_upblock", b);
            dump.stage(tag, x, (uint64_t)co * H * W);
        }

        // head: GroupNorm(96, 32 groups) -> SiLU -> conv3x3 to 3 channels
        x = groupNorm(v, x, "decoder.conv_norm_out", 96, H * W, 1);
        compact(x);
        dump.stage("14_normout", x, (uint64_t)96 * H * W);
        x = conv9(v.get("decoder.conv_out.weight"), v.get("decoder.conv_out.bias"), x, 96, 3, H, W);
        compact(x);
        dump.stage("15_rgb", x, (uint64_t)3 * H * W);

        G.eng.endStep();
        G.eng.waitStep();
        dump.flush();

        rgb.assign((size_t)3 * H * W, 0.0f);
        downloadNow(x, rgb.data(), rgb.size() * 4);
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

}  // namespace flux2vae
}  // namespace ofc
