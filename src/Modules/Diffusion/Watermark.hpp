#pragma once

#include "WatermarkAssets.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstring>
#include <string>
#include <vector>

// Pixel-space watermark used by the CLI and by anything else that writes a finished PNG
// without a browser. The web UI uses the same layout in app.js; keep both in sync.
namespace ofc::sdxl::watermark {

struct Spec {
    uint32_t width = 0;   // 0 => taken from the image
    uint32_t height = 0;  // 0 => taken from the image
    uint32_t steps = 0;
    uint64_t seed = 0;
    std::string model;    // checkpoint name, already stemmed
};

namespace detail {

constexpr int kCharFirst = 32;
constexpr int kCharLast = 126;
constexpr int kCharCount = kCharLast - kCharFirst + 1;

inline std::vector<uint8_t> unhex(const char* s) {
    std::vector<uint8_t> out;
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    int hi = -1;
    for (; *s; ++s) {
        int v = nib(*s);
        if (v < 0) continue;
        if (hi < 0) hi = v;
        else {
            out.push_back((uint8_t)((hi << 4) | v));
            hi = -1;
        }
    }
    return out;
}

struct Logo {
    uint32_t w = 0;
    uint32_t h = 0;
    std::vector<uint8_t> rgba;
};

inline const Logo& logo(bool white) {
    static const Logo w = [] {
        const char* s = assets::kLogoWhite;
        const char* colon = std::strchr(s, ':');
        Logo l;
        if (colon && std::sscanf(s, "%u,%u:", &l.w, &l.h) == 2) l.rgba = unhex(colon + 1);
        return l;
    }();
    static const Logo k = [] {
        const char* s = assets::kLogoInk;
        const char* colon = std::strchr(s, ':');
        Logo l;
        if (colon && std::sscanf(s, "%u,%u:", &l.w, &l.h) == 2) l.rgba = unhex(colon + 1);
        return l;
    }();
    return white ? w : k;
}

inline const std::vector<uint8_t>& fontBits() {
    static const std::vector<uint8_t> v = unhex(assets::kFontBits);
    return v;
}

struct FaceRef {
    const assets::Face* face = nullptr;
    size_t offset = 0;  // bit offset of glyph ' ' inside kFontBits
};

inline FaceRef pickFace(int px) {
    size_t best = 0;
    int bestDelta = 10000;
    for (size_t i = 0; i < sizeof(assets::kFaces) / sizeof(assets::kFaces[0]); i++) {
        int d = std::abs((int)assets::kFaces[i].size - px);
        if (d < bestDelta) {
            bestDelta = d;
            best = i;
        }
    }
    FaceRef r;
    r.face = &assets::kFaces[best];
    for (size_t i = 0; i < best; i++)
        r.offset += (size_t)kCharCount * assets::kFaces[i].cellW * assets::kFaces[i].cellH;
    return r;
}

inline int glyphCode(unsigned char c) {
    return c >= kCharFirst && c <= kCharLast ? c : '?';
}

inline double textWidth(const std::string& s, const FaceRef& f, double scale) {
    return (double)s.size() * f.face->advance * scale;
}

inline uint8_t byte(double v) {
    return (uint8_t)std::max(0, std::min(255, (int)std::lround(v)));
}

inline void blend(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int x, int y, uint8_t r, uint8_t g, uint8_t b,
                  double a) {
    if (a <= 0 || x < 0 || y < 0 || (uint32_t)x >= w || (uint32_t)y >= h) return;
    uint8_t* p = &rgb[((size_t)y * w + (uint32_t)x) * 3];
    p[0] = byte(p[0] * (1 - a) + r * a);
    p[1] = byte(p[1] * (1 - a) + g * a);
    p[2] = byte(p[2] * (1 - a) + b * a);
}

inline void drawGlyph(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, const FaceRef& f, double scale, int gx,
                      int gy, unsigned char ch, uint8_t r, uint8_t g, uint8_t b, double alpha, int ox, int oy) {
    const assets::Face& face = *f.face;
    int cw = std::max(1, (int)std::lround(face.cellW * scale));
    int chh = std::max(1, (int)std::lround(face.cellH * scale));
    size_t glyphBytes = (size_t)face.cellW * face.cellH;
    const std::vector<uint8_t>& bits = fontBits();
    size_t base = f.offset + (size_t)(glyphCode(ch) - kCharFirst) * glyphBytes;
    for (int y = 0; y < chh; y++) {
        int sy = std::min<int>(face.cellH - 1, (int)((double)y * face.cellH / chh));
        size_t row = base + (size_t)sy * face.cellW;
        for (int x = 0; x < cw; x++) {
            int sx = std::min<int>(face.cellW - 1, (int)((double)x * face.cellW / cw));
            double a = bits[row + sx] / 255.0 * alpha;
            if (a > 0.002) blend(rgb, w, h, gx + x + ox, gy + y + oy, r, g, b, a);
        }
    }
}

inline void drawText(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, const std::string& text, int x, int y, int px,
                     uint8_t r, uint8_t g, uint8_t b, uint8_t hr, uint8_t hg, uint8_t hb) {
    FaceRef f = pickFace(px);
    double scale = (double)px / f.face->size;
    int adv = std::max(1, (int)std::lround(f.face->advance * scale));
    // shadow first, then the glyph itself: one pass for the whole line keeps overlaps clean
    for (size_t i = 0; i < text.size(); i++)
        drawGlyph(rgb, w, h, f, scale, x + (int)i * adv, y, (unsigned char)text[i], hr, hg, hb, 0.55, 1, 1);
    for (size_t i = 0; i < text.size(); i++)
        drawGlyph(rgb, w, h, f, scale, x + (int)i * adv, y, (unsigned char)text[i], r, g, b, 1.0, 0, 0);
}

inline void drawLogo(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, bool white, int dx, int dy, int dw, int dh) {
    const Logo& l = logo(white);
    if (l.w == 0 || l.h == 0 || (size_t)l.w * l.h * 4 > l.rgba.size()) return;
    for (int y = 0; y < dh; y++) {
        double sy = (double)y * l.h / dh;
        int y0 = std::min<int>(l.h - 1, (int)sy);
        int y1 = std::min<int>(l.h - 1, y0 + 1);
        double fy = sy - y0;
        for (int x = 0; x < dw; x++) {
            double sx = (double)x * l.w / dw;
            int x0 = std::min<int>(l.w - 1, (int)sx);
            int x1 = std::min<int>(l.w - 1, x0 + 1);
            double fx = sx - x0;
            double a[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
            int px[4] = {x0, x1, x0, x1};
            int py[4] = {y0, y0, y1, y1};
            for (int k = 0; k < 4; k++) {
                const uint8_t* s = &l.rgba[((size_t)py[k] * l.w + px[k]) * 4];
                double alpha = s[3] / 255.0 * a[k];
                if (alpha > 0.002) blend(rgb, w, h, dx + x, dy + y, s[0], s[1], s[2], alpha);
            }
        }
    }
}

inline double regionLuma(const std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int x, int y, int rw, int rh) {
    x = std::max(0, x);
    y = std::max(0, y);
    rw = std::min<int>((int)w - x, rw);
    rh = std::min<int>((int)h - y, rh);
    if (rw <= 0 || rh <= 0) return 0.5;
    double sum = 0;
    int n = 0;
    for (int yy = y; yy < y + rh; yy += 3) {
        for (int xx = x; xx < x + rw; xx += 3) {
            const uint8_t* p = &rgb[((size_t)yy * w + xx) * 3];
            sum += 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            n++;
        }
    }
    return n ? sum / n / 255.0 : 0.5;
}

inline std::string cleanModel(std::string s) {
    size_t slash = s.find_last_of("/\\");
    if (slash != std::string::npos) s = s.substr(slash + 1);
    static const char* exts[] = {".safetensors", ".ckpt", ".gguf", ".bin", ".pt", ".pth", ".sft"};
    for (const char* e : exts) {
        size_t n = std::strlen(e);
        if (s.size() > n) {
            bool hit = true;
            for (size_t i = 0; i < n; i++)
                if (std::tolower((unsigned char)s[s.size() - n + i]) != e[i]) {
                    hit = false;
                    break;
                }
            if (hit) {
                s.resize(s.size() - n);
                break;
            }
        }
    }
    for (char& c : s) {
        if ((unsigned char)c < 32 || (unsigned char)c > 126) c = '?';
        else if (c == ' ' || c == '\t') c = '_';
    }
    return s;
}

}  // namespace detail

inline void apply(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, const Spec& in) {
    if (!w || !h || rgb.size() < (size_t)3 * w * h) return;
    Spec s = in;
    if (!s.width) s.width = w;
    if (!s.height) s.height = h;
    s.model = detail::cleanModel(s.model);

    std::string line1 = std::to_string(s.steps) + "_" + std::to_string(s.width) + "x" +
                        std::to_string(s.height);
    // No checkpoint name is available when decoding a legacy latent; leave the segment out
    // instead of inventing one (especially not the VAE name).
    if (!s.model.empty()) line1 += "_" + s.model;
    std::string line2 = "seed " + std::to_string(s.seed);

    const uint32_t base = std::min(w, h);
    const int pad = std::max(4, (int)std::lround(base * 0.015));
    const int maxW = std::max(8, (int)w - pad * 2);
    int px = std::max(8, (int)std::lround(base / 58.0));
    detail::FaceRef f = detail::pickFace(px);
    double scale = (double)px / f.face->size;
    while (px > 7 && std::max(detail::textWidth(line1, f, scale), detail::textWidth(line2, f, scale)) > maxW) {
        px--;
        f = detail::pickFace(px);
        scale = (double)px / f.face->size;
    }
    const int lh = std::max(5, (int)std::lround(px * 1.3));
    const double aspect = 285.0 / 48.0;
    int logoH = std::max(7, (int)std::lround(px * 1.35));
    int logoW = (int)std::lround(logoH * aspect);
    if (logoW > maxW) {
        logoW = maxW;
        logoH = std::max(7, (int)std::lround(logoW / aspect));
    }
    const int gap = std::max(1, (int)std::lround(px * 0.45));
    const int blockH = logoH + gap + lh * 2;
    const int x = pad;
    const int y = std::max(0, (int)h - pad - blockH);
    const int probeW = std::min(maxW, std::max(logoW, (int)std::lround(detail::textWidth(line1, f, scale))) + px);
    const bool dark = detail::regionLuma(rgb, w, h, x - px / 3, y - px / 3, probeW + px,
                                         blockH + (int)(px * 0.6)) < 0.52;

    uint8_t ir = dark ? 255 : 11, ig = dark ? 255 : 11, ib = dark ? 255 : 12;
    uint8_t ar = dark ? 168 : 61, ag = dark ? 200 : 98, ab = dark ? 216 : 117;
    uint8_t hr = dark ? 11 : 255, hg = dark ? 11 : 255, hb = dark ? 12 : 255;

    detail::drawLogo(rgb, w, h, dark, x, y, logoW, logoH);
    detail::drawText(rgb, w, h, line1, x, y + logoH + gap, px, ir, ig, ib, hr, hg, hb);
    detail::drawText(rgb, w, h, line2, x, y + logoH + gap + lh, px, ar, ag, ab, hr, hg, hb);
}

}  // namespace ofc::sdxl::watermark
