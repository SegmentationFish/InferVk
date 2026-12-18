// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// MOSS-Image DiT: MOSSImageTransformer from pipeline_moss_image.py. Numeric alignment target is
// tools/moss_dit_ref.py; stage dumps go to MOSS_DUMP when set.
#include "Moss.hpp"

#include "Flux2Vae.hpp"

#include "Modules/GPU/gpu_ops.hpp"
#include "Modules/Model/Gguf.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ofc {
namespace moss {

namespace {

using gpu::BufRef;
using gpu::G;

constexpr uint32_t C = 3072, HEADS = 24, HD = 128, FFN = 8192, TXTD = 4096, LAT = 128, NL = 42;
constexpr float EPS = 1e-6f;

[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }
uint32_t ceilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
uint64_t align256(uint64_t x) { return (x + 255) / 256 * 256; }

BufRef viewBytes(const BufRef& b, uint64_t off, uint64_t size) {
    const uint64_t remain = b.size > off ? b.size - off : 0;
    return BufRef{b.buf, b.offset + off, std::min(size, remain)};
}
BufRef viewBytes(const BufRef& b, uint64_t off) { return viewBytes(b, off, b.size > off ? b.size - off : 0); }
BufRef allocF(uint64_t floats) { return G.eng.stepArena().alloc(floats * 4); }
void upload(const BufRef& b, const void* src, uint64_t bytes) { G.eng.uploadNow(b, src, bytes); }
void download(const BufRef& b, void* dst, uint64_t bytes) { G.eng.downloadNow(b, dst, bytes); }

// ---------------------------------------------------------------- primitives

struct Pg {
    uint32_t M, N, K, mode, sA, sB, sC, batch, lda, ldb, ldc, pad;
};

void gemmF32(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
             uint32_t batch = 1, uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0, uint32_t lda = 0,
             uint32_t ldc = 0) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, lda, 0, ldc, 0};
    G.eng.dispatch("gemm_nt", {a, w, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmK(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
           GgmlType type, uint32_t batch = 1, uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0,
           uint32_t lda = 0, uint32_t ldc = 0) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, lda, 0, ldc, (uint32_t)type};
    G.eng.dispatch("gemm_nt_q4k", {a, w, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

void gemmNn(const BufRef& a, const BufRef& w, const BufRef& c, uint32_t M, uint32_t N, uint32_t K,
            uint32_t batch = 1, uint32_t sA = 0, uint32_t sB = 0, uint32_t sC = 0) {
    Pg pc{M, N, K, 0, sA, sB, sC, batch, 0, 0, 0, 0};
    G.eng.dispatch("gemm_nn", {a, w, c}, &pc, ceilDiv(N, 64), ceilDiv(M, 64), batch);
}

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
    uint64_t n = (uint64_t)d0 * d1 * d2 * d3;
    CopyPc pc{(uint32_t)n, d0, d1, d2, d3, os0, os1, os2, os3, ss0, ss1, ss2, ss3, mode, scale};
    G.eng.dispatch("copy_nd", {dst, src}, &pc, ceilDiv((uint32_t)n, 256), 1, 1);
}

void copyF(const BufRef& dst, const BufRef& src, uint64_t floats) {
    copyNd(dst, src, (uint32_t)floats, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0);
}

struct EwPc {
    uint32_t n, d0, d1, d2, d3;
    uint32_t as0, as1, as2, as3;
    uint32_t bs0, bs1, bs2, bs3;
    uint32_t mode;
};

void ew2(const BufRef& c, const BufRef& a, const BufRef& b, uint32_t rows, uint32_t cols, uint32_t mode,
         bool aRowBroadcast = false, bool bRowBroadcast = false) {
    EwPc pc{(uint32_t)(rows * cols), cols, rows, 1, 1, 1, aRowBroadcast ? 0u : cols, 0, 0, 1,
            bRowBroadcast ? 0u : cols, 0, 0, mode};
    G.eng.dispatch("ew2", {c, a, b}, &pc, ceilDiv((uint32_t)(rows * cols), 256), 1, 1);
}

void biasAdd(const BufRef& x, const BufRef& b, uint32_t rows, uint32_t cols) {
    ew2(x, x, b, rows, cols, 0, false, true);
}

void rmsnorm(const BufRef& x, const BufRef& w, const BufRef& y, uint32_t rows, uint32_t d) {
    struct PC { uint32_t rows, d; float eps; } pc{rows, d, EPS};
    G.eng.dispatch("rmsnorm_fwd", {x, w, y}, &pc, rows, 1, 1);
}

void unary(const BufRef& x, const BufRef& y, uint32_t n, uint32_t mode) {
    struct PC { uint32_t n, mode; } pc{n, mode};
    G.eng.dispatch("unary_fwd", {x, y}, &pc, ceilDiv(n, 256), 1, 1);
}

void addConst(const BufRef& x, uint32_t n, float k) {
    struct PC { uint32_t n; float k; } pc{n, k};
    G.eng.dispatch("add_const", {x}, &pc, ceilDiv(n, 256), 1, 1);
}

void softmax(const BufRef& s, const BufRef& p, uint32_t rows, uint32_t cols) {
    struct PC { uint32_t rows, cols; } pc{rows, cols};
    G.eng.dispatch("softmax_fwd", {s, p}, &pc, rows, 1, 1);
}

void ropeApply(const BufRef& x, const BufRef& tab, const BufRef& y, uint32_t rows, uint32_t heads,
               uint32_t tabOffFloats) {
    struct PC { uint32_t rows, heads, tabOff, pad; } pc{rows, heads, tabOffFloats, 0};
    G.eng.dispatch("moss_rope", {x, tab, y}, &pc, ceilDiv(rows * 64u, 64), 1, 1);
}

// hidden and gate may alias one fused buffer (fused=true: [rows][2*half]) or be separate [rows][half].
void situ(const BufRef& hidden, const BufRef& gate, const BufRef& out, uint32_t rows, uint32_t half,
          bool fused) {
    struct PC { uint32_t rows, half, hStride, gStride; } pc{rows, half, fused ? 2 * half : half,
                                                           fused ? 2 * half : half};
    G.eng.dispatch("moss_situ", {hidden, gate, out}, &pc, ceilDiv(rows * half, 256), 1, 1);
}

// ---------------------------------------------------------------- GGUF weight table

bool kQuant(GgmlType t) {
    return t == GgmlType::Q2_K || t == GgmlType::Q3_K || t == GgmlType::Q4_K || t == GgmlType::Q5_K ||
           t == GgmlType::Q6_K;
}

struct Mat {
    BufRef buf{};
    uint32_t rows = 0, cols = 0;
    GgmlType type = GgmlType::F32;
    bool kv = false;
    uint64_t rowBytes = 0;
};

struct Transformer {
    GgufFile gg;
    std::unordered_map<std::string, Mat> w;

    bool has(const std::string& n) const { return w.find(n) != w.end(); }
    const Mat& get(const std::string& n) const {
        auto it = w.find(n);
        if (it == w.end()) fail("MOSS tensor missing: " + n);
        return it->second;
    }
    uint64_t planBytes() const {
        uint64_t total = 0;
        for (const auto& t : gg.tensors()) {
            if (kQuant(t.type)) total += align256(t.nbytes);
            else total += align256(t.nElems() * 4);
        }
        return total;
    }
    void loadAll() {
        for (const auto& t : gg.tensors()) {
            Mat m;
            auto sh = t.shape();
            m.rows = (uint32_t)sh.first;
            m.cols = (uint32_t)sh.second;
            m.type = t.type;
            m.kv = kQuant(t.type);
            if (m.kv) {
                if (m.cols % 256) fail("K-quant width not divisible by 256: " + t.name);
                m.rowBytes = (uint64_t)(m.cols / 256) * ggmlTypeBlockBytes(t.type);
                std::vector<uint8_t> raw;
                if (!gg.readRaw(t, raw)) fail("short read " + t.name);
                m.buf = gpu::allocParam(align256(raw.size()));
                upload(m.buf, raw.data(), raw.size());
            } else {
                std::vector<float> f = gg.readFloat(t.name);
                m.buf = gpu::allocParam(align256((uint64_t)f.size() * 4));
                upload(m.buf, f.data(), (uint64_t)f.size() * 4);
            }
            w[t.name] = m;
        }
    }
};

// y = x @ W^T (+ bias); x is (rows, cols), W is (out, cols), y is (rows, out).
BufRef linearB(const Transformer& tr, const BufRef& x, const std::string& prefix, uint32_t rows, bool bias) {
    const Mat& m = tr.get(prefix + ".weight");
    BufRef y = allocF((uint64_t)rows * m.rows);
    if (m.kv) gemmK(x, m.buf, y, rows, m.rows, m.cols, m.type);
    else gemmF32(x, m.buf, y, rows, m.rows, m.cols);
    if (bias && tr.has(prefix + ".bias")) biasAdd(y, tr.get(prefix + ".bias").buf, rows, m.rows);
    return y;
}

// ---------------------------------------------------------------- attention

// Dense (unmasked) attention, 24 heads x 128, q/k/v/out are (T, heads*hd).
BufRef attention(const BufRef& q, const BufRef& k, const BufRef& v, uint32_t T, uint32_t heads,
                 uint32_t hd) {
    const uint32_t Cw = heads * hd;
    BufRef out = allocF((uint64_t)T * Cw);
    const uint64_t mark = G.eng.stepArena().used();
    BufRef qp = allocF((uint64_t)T * hd);
    BufRef kp = allocF((uint64_t)T * hd);
    BufRef vp = allocF((uint64_t)T * hd);
    BufRef S = allocF((uint64_t)T * T);
    BufRef P = allocF((uint64_t)T * T);
    BufRef O = allocF((uint64_t)T * hd);
    const float scale = 1.0f / std::sqrt((float)hd);
    for (uint32_t h = 0; h < heads; h++) {
        copyNd(qp, viewBytes(q, (uint64_t)h * hd * 4), hd, T, 1, 1, 1, hd, 0, 0, 1, Cw, 0, 0, scale);
        copyNd(kp, viewBytes(k, (uint64_t)h * hd * 4), hd, T, 1, 1, 1, hd, 0, 0, 1, Cw, 0, 0);
        copyNd(vp, viewBytes(v, (uint64_t)h * hd * 4), hd, T, 1, 1, 1, hd, 0, 0, 1, Cw, 0, 0);
        gemmF32(qp, kp, S, T, T, hd);
        softmax(S, P, T, T);
        gemmNn(P, vp, O, T, hd, T);
        copyNd(viewBytes(out, (uint64_t)h * hd * 4), O, hd, T, 1, 1, 1, Cw, 0, 0, 1, hd, 0, 0);
    }
    G.eng.stepArena().rewind(mark);
    return out;
}

// ---------------------------------------------------------------- stage dumps

void writeF32(const std::string& path, const std::vector<float>& v) {
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(v.data(), 4, v.size(), f);
        std::fclose(f);
    }
}

struct Session {
    Transformer tr;
    uint32_t h = 0, w = 0, img = 0;
    std::string dump;
    uint32_t ropeSeq = 0;
    std::vector<float> ropeHost;
    BufRef outStage;
    struct Pending { std::string tag; BufRef buf; uint64_t floats; };
    std::vector<Pending> pending;
    bool ready = false;

    void dumpStage(const std::string& tag, const BufRef& b, uint64_t floats) {
        if (dump.empty()) return;
        BufRef dst = gpu::allocParam(align256(floats * 4));
        copyF(dst, b, floats);
        pending.push_back({tag, dst, floats});
    }
    void flushDumps() {
        for (auto& p : pending) {
            std::vector<float> v((size_t)p.floats);
            download(p.buf, v.data(), p.floats * 4);
            writeF32(dump + "/" + p.tag + ".f32", v);
        }
        pending.clear();
    }

    void buildRope(uint32_t S) {
        if (ropeSeq == S) return;
        ropeSeq = S;
        const uint32_t T = img + S;
        ropeHost.assign((size_t)T * 128, 0.0f);
        double bands[16];
        for (int i = 0; i < 16; i++) bands[i] = 1.0 / std::pow(10000.0, (double)i / 16.0);
        auto put = [&](uint32_t tok, double r, double f, double hh, double ww) {
            const double coord[4] = {r, f, hh, ww};
            for (int c = 0; c < 4; c++)
                for (int b = 0; b < 16; b++) {
                    const double ph = coord[c] * bands[b];
                    ropeHost[(size_t)tok * 128 + c * 16 + b] = (float)std::sin(ph);
                    ropeHost[(size_t)tok * 128 + 64 + c * 16 + b] = (float)std::cos(ph);
                }
        };
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++)
                put(y * w + x, 0.0, (double)S, (double)y - (h - 1) / 2.0, (double)x - (w - 1) / 2.0);
        for (uint32_t t = 0; t < S; t++) put(img + t, 0.0, (double)t, 0.0, 0.0);
    }

    BufRef textEmbed(const BufRef& cond, uint32_t S, const BufRef& ropeTab) {
        BufRef x = linearB(tr, cond, "text_embedder.proj", S, true);
        for (int b = 0; b < 2; b++) {
            const std::string p = "text_embedder.blocks." + std::to_string(b);
            BufRef xn = allocF((uint64_t)S * C);
            rmsnorm(x, tr.get(p + ".norm1.weight").buf, xn, S, C);
            BufRef qkv = linearB(tr, xn, p + ".qkv", S, true);
            BufRef q = allocF((uint64_t)S * C), k = allocF((uint64_t)S * C), v = allocF((uint64_t)S * C);
            copyNd(q, qkv, C, S, 1, 1, 1, C, 0, 0, 1, 3 * C, 0, 0);
            copyNd(k, viewBytes(qkv, (uint64_t)C * 4), C, S, 1, 1, 1, C, 0, 0, 1, 3 * C, 0, 0);
            copyNd(v, viewBytes(qkv, (uint64_t)2 * C * 4), C, S, 1, 1, 1, C, 0, 0, 1, 3 * C, 0, 0);
            rmsnorm(q, tr.get(p + ".q_norm.weight").buf, q, S * HEADS, HD);
            rmsnorm(k, tr.get(p + ".k_norm.weight").buf, k, S * HEADS, HD);
            BufRef qr = allocF((uint64_t)S * C), kr = allocF((uint64_t)S * C);
            ropeApply(q, ropeTab, qr, S * HEADS, HEADS, img * 128);
            ropeApply(k, ropeTab, kr, S * HEADS, HEADS, img * 128);
            BufRef a = attention(qr, kr, v, S, HEADS, HD);
            BufRef proj = linearB(tr, a, p + ".proj", S, true);
            BufRef x1 = allocF((uint64_t)S * C);
            ew2(x1, x, proj, S, C, 0);
            BufRef y = allocF((uint64_t)S * C);
            rmsnorm(x1, tr.get(p + ".norm2.weight").buf, y, S, C);
            BufRef gate = linearB(tr, y, p + ".ffn_gate", S, true);
            BufRef up = linearB(tr, y, p + ".ffn_up", S, true);
            BufRef act = allocF((uint64_t)S * FFN);
            situ(up, gate, act, S, FFN, false);
            BufRef down = linearB(tr, act, p + ".ffn_down", S, true);
            BufRef out = allocF((uint64_t)S * C);
            ew2(out, x1, down, S, C, 0);
            x = out;
        }
        return x;
    }

    BufRef block(const BufRef& x, const BufRef& mod, const BufRef& ropeTab, uint32_t l, uint32_t T, bool probe) {
        const std::string p = "layers." + std::to_string(l);
        const uint64_t n = (uint64_t)T * C;
        auto mrow = [&](uint32_t r) { return viewBytes(mod, (uint64_t)r * C * 4, (uint64_t)C * 4); };

        BufRef pre = allocF(n);
        rmsnorm(x, tr.get(p + ".norm1.weight").buf, pre, T, C);
        ew2(pre, pre, mrow(1), T, C, 1, false, true);
        ew2(pre, pre, mrow(0), T, C, 0, false, true);
        if (probe) dumpStage("b0_pre", pre, n);

        BufRef q = linearB(tr, pre, p + ".proj.q", T, false);
        BufRef k = linearB(tr, pre, p + ".proj.k", T, false);
        BufRef v = linearB(tr, pre, p + ".proj.v", T, false);
        rmsnorm(q, tr.get(p + ".q_norm.weight").buf, q, T * HEADS, HD);
        rmsnorm(k, tr.get(p + ".k_norm.weight").buf, k, T * HEADS, HD);
        if (probe) dumpStage("b0_q", q, n);
        BufRef qr = allocF(n), kr = allocF(n);
        ropeApply(q, ropeTab, qr, T * HEADS, HEADS, 0);
        ropeApply(k, ropeTab, kr, T * HEADS, HEADS, 0);
        if (probe) dumpStage("b0_qr", qr, n);

        BufRef a = attention(qr, kr, v, T, HEADS, HD);
        if (probe) dumpStage("b0_attn", a, n);
        BufRef o = linearB(tr, a, p + ".proj.o", T, false);
        ew2(o, o, mrow(2), T, C, 1, false, true);
        BufRef x1 = allocF(n);
        ew2(x1, x, o, T, C, 0);
        if (probe) dumpStage("b0_x1", x1, n);

        BufRef post = allocF(n);
        rmsnorm(x1, tr.get(p + ".norm2.weight").buf, post, T, C);
        ew2(post, post, mrow(4), T, C, 1, false, true);
        ew2(post, post, mrow(3), T, C, 0, false, true);
        BufRef upg = linearB(tr, post, p + ".proj.ffn_up_gate", T, false);
        BufRef act = allocF((uint64_t)T * FFN);
        situ(upg, viewBytes(upg, (uint64_t)FFN * 4), act, T, FFN, true);
        if (probe) dumpStage("b0_situ", act, (uint64_t)T * FFN);
        BufRef down = linearB(tr, act, p + ".proj.ffn_down", T, false);
        ew2(down, down, mrow(5), T, C, 1, false, true);
        BufRef out = allocF(n);
        ew2(out, x1, down, T, C, 0);
        return out;
    }

    bool begin(const std::string& ggufPath, const std::string& spvDir, int hh, int ww, std::string& err) {
        try {
            if (hh <= 0 || ww <= 0) fail("latent grid must be positive");
            h = (uint32_t)hh;
            w = (uint32_t)ww;
            img = h * w;
            if (const char* dd = std::getenv("MOSS_DUMP")) dump = dd;
            if (!tr.gg.open(ggufPath, &err)) fail("cannot open " + ggufPath + ": " + err);
            G.paramBytes = tr.planBytes();
            G.allocGradArena = false;
            G.stepBytes = (uint64_t)(std::getenv("MOSS_STEP_MB") ? std::atoi(std::getenv("MOSS_STEP_MB")) : 768) << 20;
            G.scratchBytes = 64ull << 20;
            gpu::gInit(spvDir);
            ready = true;
            tr.loadAll();
            outStage = gpu::gScratchAlloc(align256((uint64_t)img * LAT * 4));
            std::printf("moss: %zu tensors, weights %.2f GB, step %.0f MB\n", tr.w.size(),
                        G.paramBytes / (double)(1ull << 30), G.stepBytes / 1048576.0);
            std::fflush(stdout);
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            close();
            return false;
        }
    }

    void close() {
        if (!ready) return;
        ready = false;
        tr.w.clear();
        gpu::gShutdown();
    }

    bool forward(const std::vector<float>& cond, int condSeq, const std::vector<float>& latent, float timestep,
                 int skipLayer, std::vector<float>& out, std::string& err) {
        const uint32_t S = (uint32_t)condSeq;
        const uint32_t T = img + S;
        const uint64_t n = (uint64_t)T * C;
        try {
            if (!ready) fail("session is not open");
            if (S == 0 || cond.size() != (size_t)S * TXTD) fail("conditioning is not (seq, 4096)");
            if (latent.size() != (size_t)LAT * img) fail("latent is not (128, h, w)");
            buildRope(S);

            G.eng.beginStep();
            BufRef ropeTab = allocF((uint64_t)T * 128);
            upload(ropeTab, ropeHost.data(), ropeHost.size() * 4);

            BufRef x = allocF(n);

            // video embedder: latent (128, h*w) -> tokens (img, 128) -> Linear(128, 3072) + bias
            {
                std::vector<float> vh((size_t)img * LAT);
                for (uint32_t t = 0; t < img; t++)
                    for (uint32_t c = 0; c < LAT; c++) vh[(size_t)t * LAT + c] = latent[(size_t)c * img + t];
                BufRef vb = allocF((uint64_t)img * LAT);
                upload(vb, vh.data(), vh.size() * 4);
                BufRef video = linearB(tr, vb, "video_embedder", img, true);
                copyF(x, video, (uint64_t)img * C);
                if (!dump.empty()) dumpStage("video", video, (uint64_t)img * C);
            }
            // text embedder
            {
                BufRef cb = allocF((uint64_t)S * TXTD);
                upload(cb, cond.data(), cond.size() * 4);
                BufRef text = textEmbed(cb, S, ropeTab);
                copyF(viewBytes(x, (uint64_t)img * C * 4), text, (uint64_t)S * C);
                if (!dump.empty()) dumpStage("text", text, (uint64_t)S * C);
            }
            if (!dump.empty()) dumpStage("combined", x, n);

            // time tower
            BufRef mod, head;
            {
                const int half = 128;
                std::vector<float> emb(256);
                for (int i = 0; i < half; i++) {
                    const double f = std::pow(10000.0, -(double)i / half);
                    const double ph = (double)timestep * f;
                    emb[(size_t)i] = (float)std::cos(ph);
                    emb[(size_t)half + i] = (float)std::sin(ph);
                }
                BufRef te = allocF(256);
                upload(te, emb.data(), emb.size() * 4);
                BufRef t = linearB(tr, te, "time_embedding.0", 1, true);
                unary(t, t, C, 2);  // SiLU
                t = linearB(tr, t, "time_embedding.2", 1, true);
                if (!dump.empty()) dumpStage("time", t, C);
                mod = linearB(tr, t, "shared_block_modulation", 1, true);
                addConst(viewBytes(mod, (uint64_t)C * 4), C, 1.0f);        // 1 + scale_a
                addConst(viewBytes(mod, (uint64_t)4 * C * 4), C, 1.0f);    // 1 + scale_f
                if (!dump.empty()) dumpStage("mod", mod, (uint64_t)6 * C);
                head = linearB(tr, t, "video_head_modulation", 1, true);
                addConst(viewBytes(head, (uint64_t)C * 4), C, 1.0f);       // 1 + head scale
                if (!dump.empty()) dumpStage("head", head, (uint64_t)2 * C);
            }

            // 42 blocks (MOSS_LAYERS truncates the stack for layer-by-layer alignment tests)
            const uint32_t maxLayers = std::getenv("MOSS_LAYERS") ? (uint32_t)std::atoi(std::getenv("MOSS_LAYERS")) : NL;
            for (uint32_t l = 0; l < maxLayers; l++) {
                if ((int)l == skipLayer) continue;
                const uint64_t mark = G.eng.stepArena().used();
                const bool probe = (l == 0 && !dump.empty());
                BufRef y = block(x, mod, ropeTab, l, T, probe);
                copyF(x, y, n);
                G.eng.stepArena().rewind(mark);
                if (!dump.empty() && (l < 2 || l == maxLayers - 1)) {
                    char tag[32];
                    std::snprintf(tag, sizeof tag, "block%02u", l);
                    dumpStage(tag, x, n);
                }
            }

            // final norm + head modulation on the video tokens only (they are the first img rows)
            BufRef xv = viewBytes(x, 0, (uint64_t)img * C * 4);
            BufRef xn = allocF((uint64_t)img * C);
            rmsnorm(xv, tr.get("final_norm_video.weight").buf, xn, img, C);
            ew2(xn, xn, viewBytes(head, (uint64_t)C * 4), img, C, 1, false, true);
            ew2(xn, xn, head, img, C, 0, false, true);
            if (!dump.empty()) dumpStage("final", xn, (uint64_t)img * C);
            BufRef fin = linearB(tr, xn, "final_linear_video", img, false);
            if (!dump.empty()) dumpStage("out", fin, (uint64_t)img * LAT);
            copyF(outStage, fin, (uint64_t)img * LAT);

            G.eng.endStep();
            G.eng.waitStep();
            flushDumps();

            std::vector<float> fh((size_t)img * LAT);
            download(outStage, fh.data(), fh.size() * 4);
            out.assign((size_t)LAT * img, 0.0f);
            for (uint32_t t = 0; t < img; t++)
                for (uint32_t c = 0; c < LAT; c++) out[(size_t)c * img + t] = fh[(size_t)t * LAT + c];
            return true;
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }
    }
};

}  // namespace

bool ditForward(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& cond,
                int condSeq, const std::vector<float>& latent, int h, int w, float timestep,
                std::vector<float>& out, std::string& err, int skipLayer) {
    Session s;
    if (!s.begin(ditGguf, spvDir, h, w, err)) return false;
    const bool ok = s.forward(cond, condSeq, latent, timestep, skipLayer, out, err);
    s.close();
    return ok;
}

// ---------------------------------------------------------------- scheduler + sampler

namespace {

std::vector<double> sigmaGrid(int count, double shift) {
    const double total = 1000.0;
    const double lower = shift / (total + shift - 1.0);
    std::vector<double> out((size_t)count);
    for (int i = 0; i < count; i++) {
        const double v = count == 1 ? 1.0 : 1.0 + (lower - 1.0) * (double)i / (double)(count - 1);
        out[(size_t)i] = shift * v / (1.0 + (shift - 1.0) * v);
    }
    return out;
}

// MOSSImageScheduler.set_timesteps: shifted grid snapped to the reversed 1000-point training grid,
// ties to the lower index, duplicates collapsed.
std::vector<float> mossSigmas(int steps) {
    const std::vector<double> sg = sigmaGrid(steps, 5.0);
    std::vector<double> train = sigmaGrid(1000, 1.0);
    std::reverse(train.begin(), train.end());
    const int total = (int)train.size();
    std::vector<double> snapped;
    for (double s : sg) {
        int upper = (int)(std::lower_bound(train.begin(), train.end(), s) - train.begin());
        if (upper > total - 1) upper = total - 1;
        int lower = std::max(upper - 1, 0);
        int nearest = (std::fabs(s - train[(size_t)lower]) <= std::fabs(train[(size_t)upper] - s)) ? lower : upper;
        const double v = train[(size_t)nearest];
        if (snapped.empty() || snapped.back() != v) snapped.push_back(v);
    }
    std::vector<float> out(snapped.size());
    for (size_t i = 0; i < snapped.size(); i++) out[i] = (float)snapped[i];
    return out;
}

}  // namespace

bool sample(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& posCond,
            int posSeq, const std::vector<float>& negCond, int negSeq, int h, int w, int steps,
            float guidance, unsigned seed, std::vector<float>& latent, std::string& err) {
    try {
        if (steps < 1) steps = 50;
        if (guidance <= 0.0f) guidance = 1.0f;
        std::vector<float> sig = mossSigmas(steps);
        const int nSteps = (int)sig.size();
        std::mt19937 rng(seed ? seed : 1234u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        latent.assign((size_t)LAT * h * w, 0.0f);
        for (float& v : latent) v = nd(rng);

        Session s;
        if (!s.begin(ditGguf, spvDir, h, w, err)) return false;
        const bool verbose = std::getenv("MOSS_DEBUG") != nullptr;
        const bool doCfg = guidance != 1.0f && negSeq > 0;
        for (int i = 0; i < nSteps; i++) {
            const auto t0 = std::chrono::steady_clock::now();
            const float t = sig[(size_t)i] * 1000.0f;
            std::vector<float> pos, neg;
            if (!s.forward(posCond, posSeq, latent, t, -1, pos, err)) {
                s.close();
                return false;
            }
            if (doCfg) {
                if (!s.forward(negCond, negSeq, latent, t, 22, neg, err)) {
                    s.close();
                    return false;
                }
                for (size_t k = 0; k < latent.size(); k++) pos[k] = neg[k] + guidance * (pos[k] - neg[k]);
            }
            const float sigmaNext = (i + 1 < nSteps) ? sig[(size_t)i + 1] : 0.0f;
            const float d = sigmaNext - sig[(size_t)i];
            for (size_t k = 0; k < latent.size(); k++) latent[k] += d * pos[k];
            if (verbose) {
                double lr = 0, vr = 0;
                for (float v : latent) lr += (double)v * v;
                for (float v : pos) vr += (double)v * v;
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("  step %d/%d sigma %.5f lat_rms %.4f vel_rms %.4f %.0f ms\n", i + 1, nSteps,
                            sig[(size_t)i], std::sqrt(lr / (double)latent.size()), std::sqrt(vr / (double)pos.size()), ms);
                std::fflush(stdout);
            }
        }
        s.close();
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

// ---------------------------------------------------------------- text tower glue

std::string chatPrompt(const std::string& prompt) {
    // apply_chat_template([{role:user, content:prompt}], enable_thinking=True, add_generation_prompt=True)
    return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n";
}

bool encodeText(lm::LmModel& model, const std::string& prompt, std::vector<float>& cond, int& seq,
                std::string& err) {
    const std::string text = chatPrompt(prompt);
    const std::vector<int> ids = model.tokenizer().encodeSpecial(text);
    if (ids.empty()) {
        err = "prompt tokenized to nothing";
        return false;
    }
    std::vector<float> hidden;
    int pos = 0;
    const int nLayer = model.config().nLayer;
    if (!model.evalTaps(ids, pos, std::vector<int>{nLayer}, hidden, err)) return false;
    const int D = model.config().dim;
    if (D != TXTD) {
        err = "text encoder hidden size is " + std::to_string(D) + ", MOSS expects 4096";
        return false;
    }
    cond = std::move(hidden);
    seq = (int)ids.size();
    return true;
}

// ---------------------------------------------------------------- layout prompt (bbox control)

namespace {

void jsonEscape(std::string& out, const std::string& v) {
    out.push_back('"');
    for (unsigned char c : v) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    out.push_back('"');
}

void jsonNumber(std::string& out, double v) {
    const double r = std::round(v * 1000.0) / 1000.0;
    if (std::fabs(r - std::round(r)) < 1e-9) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%lld", (long long)std::llround(r));
        out += buf;
    } else {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.3f", r);
        // trim trailing zeros and a trailing dot
        std::string s2(buf);
        while (!s2.empty() && s2.back() == '0') s2.pop_back();
        if (!s2.empty() && s2.back() == '.') s2.pop_back();
        out += s2;
    }
}

}  // namespace

std::string layoutPrompt(const std::vector<sdxl::MossBox>& boxes, const std::string& caption,
                         const std::vector<std::string>& meta, int canvasW, int canvasH) {
    std::string out = "{\"summary\":{\"meta\":[";
    for (size_t i = 0; i < meta.size(); i++) {
        if (i) out.push_back(',');
        jsonEscape(out, meta[i]);
    }
    out += "],\"canvas\":\"single\",\"caption\":";
    jsonEscape(out, caption);
    out += "},\"items\":[";
    const double hx = canvasW / 2.0, hy = canvasH / 2.0;
    for (size_t i = 0; i < boxes.size(); i++) {
        const sdxl::MossBox& b = boxes[i];
        if (i) out.push_back(',');
        float x1 = b.x1, x2 = b.x2, y1 = b.y1, y2 = b.y2;
        if (x1 > x2) std::swap(x1, x2);
        if (y1 > y2) std::swap(y1, y2);
        out += "{\"label\":";
        jsonEscape(out, b.label.empty() ? "object" : b.label);
        out += ",\"caption\":";
        jsonEscape(out, b.caption);
        if (b.hasText) {
            out += ",\"text\":";
            jsonEscape(out, b.text);
        }
        out += ",\"bbox\":[";
        jsonNumber(out, (double)y1 - hy);
        out.push_back(',');
        jsonNumber(out, (double)x1 - hx);
        out.push_back(',');
        jsonNumber(out, (double)y2 - hy);
        out.push_back(',');
        jsonNumber(out, (double)x2 - hx);
        out += "]}";
    }
    out += "],\"bbox_coord_space\":\"abs_centralized\",\"bbox_format\":\"yxyx\"}";
    return out;
}

std::string promptFor(const sdxl::GenParams& p, int canvasW, int canvasH) {
    if (!p.layoutJson.empty()) return p.layoutJson;
    if (p.boxes.empty()) return p.prompt;
    const std::string& cap = p.layoutCaption.empty() ? p.prompt : p.layoutCaption;
    return layoutPrompt(p.boxes, cap, p.layoutMeta, canvasW, canvasH);
}

// ---------------------------------------------------------------- full pipeline (image --arch moss)

namespace {
void report(const sdxl::ProgressFn& fn, sdxl::Progress::Kind k, int step, int steps, double frac,
            const std::string& text) {
    if (!fn) return;
    sdxl::Progress p;
    p.kind = k;
    p.step = step;
    p.steps = steps;
    p.progress = std::max(0.0, std::min(1.0, frac));
    p.text = text;
    fn(p);
}
}  // namespace

bool run(const sdxl::GenParams& in, const sdxl::ProgressFn& onProgress, sdxl::RunResult& res) {
    sdxl::GenParams p = in;
    const auto tStart = std::chrono::steady_clock::now();
    try {
        if (p.spvDir.empty()) p.spvDir = "shaders";
        if (p.models.dit.empty()) fail("MOSS needs --dit <MOSS-Image-SFT-Q4_K_M.gguf> or -m <model-dir>");
        if (p.models.qwen.empty()) fail("MOSS needs --qwen <Qwen3.5-9B-Q4_K_M.gguf> or -m <model-dir>");
        if (p.models.vae.empty()) fail("MOSS needs --vae <flux2_vae.safetensors> or -m <model-dir>");
        const uint32_t W = p.width, H = p.height ? p.height : p.width;
        if (W == 0 || H == 0 || W % 16 || H % 16) fail("MOSS needs width/height divisible by 16");
        const uint32_t lw = W / 16, lh = H / 16;
        const std::string posPrompt = promptFor(p, (int)W, (int)H);
        if (posPrompt.empty()) fail("MOSS needs --prompt or --box / --layout");

        // ---- Qwen3.5 text tower (streaming; 5.7 GB Q4_K_M does not stay resident on 8 GB)
        std::vector<float> posCond, negCond;
        int posSeq = 0, negSeq = 0;
        std::string deviceName;
        {
            report(onProgress, sdxl::Progress::Kind::Encode, 0, 0, 0.03, "loading Qwen3.5 text encoder");
            std::string err;
            lm::LmModel model;
            lm::LmModel::Options lo;
            lo.ctx = 1024;
            lo.chunk = 16;
            lo.stageMb = 128;
            lo.forceStream = !std::getenv("MOSS_TE_RESIDENT");
            if (!model.load(p.models.qwen, p.spvDir, lo, err)) fail("Qwen3.5 load failed: " + err);
            deviceName = gpu::G.eng.deviceName();
            report(onProgress, sdxl::Progress::Kind::Encode, 0, 0, 0.08, "encoding prompt");
            if (!encodeText(model, posPrompt, posCond, posSeq, err)) fail("encode failed: " + err);
            if (p.cfg > 1.0f) {
                if (!encodeText(model, p.negative, negCond, negSeq, err)) fail("negative encode failed: " + err);
            }
            gpu::gShutdown();
        }
        std::printf("moss: prompt %d tokens%s, canvas %ux%u (latent %ux%u)\n", posSeq,
                    p.cfg > 1.0f ? (", negative " + std::to_string(negSeq) + " tokens").c_str() : "", W, H, lw, lh);
        std::fflush(stdout);

        // ---- DiT sampling
        report(onProgress, sdxl::Progress::Kind::Load, 0, 0, 0.15, "loading MOSS DiT");
        std::vector<float> lat;
        std::string err;
        const auto tS = std::chrono::steady_clock::now();
        if (!sample(p.models.dit, p.spvDir, posCond, posSeq, negCond, negSeq, (int)lh, (int)lw, p.steps, p.cfg,
                    p.seed, lat, err))
            fail("sampling failed: " + err);
        const double sampleMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tS).count();
        if (p.saveLatent && !p.latentOut.empty()) {
            if (FILE* f = std::fopen(p.latentOut.c_str(), "wb")) {
                std::fwrite(lat.data(), 4, lat.size(), f);
                std::fclose(f);
            }
        }
        report(onProgress, sdxl::Progress::Kind::Step, p.steps, p.steps, 0.85, "sampling done");

        // ---- FLUX.2 VAE decode
        report(onProgress, sdxl::Progress::Kind::Decode, 0, 0, 0.90, "decoding FLUX.2 VAE");
        std::vector<float> rgb;
        const auto tV = std::chrono::steady_clock::now();
        if (!flux2vae::decode(p.models.vae, p.spvDir, lat, (int)lh, (int)lw, rgb, err))
            fail("FLUX.2 VAE decode failed: " + err);
        const double vaeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tV).count();
        std::printf("moss: %d steps in %.1f s, VAE %.1f s\n", p.steps, sampleMs / 1000.0, vaeMs / 1000.0);
        std::fflush(stdout);

        res.image.width = W;
        res.image.height = H;
        res.image.rgb = std::move(rgb);
        res.outPath = p.outPath;
        res.modelName = "MOSS-Image";
        res.device = deviceName;
        res.seed = p.seed;
        res.width = W;
        res.height = H;
        res.steps = p.steps;
        res.totalMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tStart).count();
        if (!sdxl::writeImageOut(p.outPath, res.image.rgb, W, H, p.pngCompress,
                                 p.infoOut ? sdxl::infoText(p, res.modelName, res.device) : std::string(),
                                 "MOSS-Image", p.watermark, p))
            fail("cannot write " + p.outPath);
        report(onProgress, sdxl::Progress::Kind::Done, p.steps, p.steps, 1.0, "done");
        return true;
    } catch (const std::exception& ex) {
        res.ok = false;
        res.error = ex.what();
        return false;
    }
}

}  // namespace moss
}  // namespace ofc
