#pragma once

#include "WatermarkAssets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

// Pixel-space watermark used by the CLI and by anything else that writes a finished PNG
// without a browser. The web UI uses the same layout in app.js; keep both in sync.
namespace ofc::sdxl::watermark {

struct Spec {
    enum class Style : uint8_t { Shadow, Invert, Frame };

    uint32_t width = 0;   // 0 => taken from the image
    uint32_t height = 0;  // 0 => taken from the image
    uint32_t steps = 0;
    uint64_t seed = 0;
    std::string model;    // checkpoint name, already stemmed
    Style style = Style::Shadow;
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

// The embedded master is the white variant. Non-brand pixels are tinted at draw time;
// VK red is detected from the source and always kept as #ac162c.
inline const Logo& logo() {
    static const Logo l = [] {
        const char* s = assets::kLogoWhite;
        const char* colon = std::strchr(s, ':');
        Logo v;
        if (colon && std::sscanf(s, "%u,%u:", &v.w, &v.h) == 2) v.rgba = unhex(colon + 1);
        return v;
    }();
    return l;
}

// Camera-strip badge: the supplied SVG adapted to the light strip — transparent field, ink
// arrows/text and VK red — so no black block is pasted onto the bar. VK red is re-asserted.
inline const Logo& stripLogo() {
    static const Logo l = [] {
        const char* s = assets::kStripLogo;
        const char* colon = std::strchr(s, ':');
        Logo v;
        if (colon && std::sscanf(s, "%u,%u:", &v.w, &v.h) == 2) v.rgba = unhex(colon + 1);
        return v;
    }();
    return l;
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

inline std::string fitLine(std::string s, const FaceRef& f, double scale, double maxW) {
    if (textWidth(s, f, scale) <= maxW) return s;
    while (s.size() > 12 && textWidth(s, f, scale) > maxW) s.pop_back();
    if (s.size() > 12) s.back() = '.';
    return s;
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

inline void fillRect(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int x, int y, int rw, int rh, uint8_t r,
                     uint8_t g, uint8_t b, double a = 1.0) {
    for (int yy = std::max(0, y); yy < std::min<int>((int)h, y + rh); yy++)
        for (int xx = std::max(0, x); xx < std::min<int>((int)w, x + rw); xx++)
            blend(rgb, w, h, xx, yy, r, g, b, a);
}

inline void frameRect(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int x, int y, int rw, int rh, uint8_t r,
                      uint8_t g, uint8_t b, double a) {
    if (rw <= 0 || rh <= 0) return;
    for (int xx = x; xx < x + rw; xx++) {
        blend(rgb, w, h, xx, y, r, g, b, a);
        blend(rgb, w, h, xx, y + rh - 1, r, g, b, a);
    }
    for (int yy = y; yy < y + rh; yy++) {
        blend(rgb, w, h, x, yy, r, g, b, a);
        blend(rgb, w, h, x + rw - 1, yy, r, g, b, a);
    }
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

// A 12-pass halo. Strength is per style: shadow uses a strong dark halo, invert a faint
// one, frame a light accent glow. Drawing the halo before the glyph keeps overlaps clean.
inline void drawText(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, const std::string& text, int x, int y, int px,
                     uint8_t r, uint8_t g, uint8_t b, uint8_t sr, uint8_t sg, uint8_t sb, double strength) {
    FaceRef f = pickFace(px);
    double scale = (double)px / f.face->size;
    int adv = std::max(1, (int)std::lround(f.face->advance * scale));
    if (strength > 0) {
        struct Tap { int dx, dy; double w; };
        static const Tap taps[] = {
            {-2,  0, 0.09}, { 2,  0, 0.09}, { 0, -2, 0.09}, { 0,  2, 0.09},
            {-1, -1, 0.11}, { 1, -1, 0.11}, {-1,  1, 0.11}, { 1,  1, 0.11},
            {-1,  0, 0.12}, { 1,  0, 0.12}, { 0, -1, 0.12}, { 0,  1, 0.12},
        };
        for (const Tap& t : taps)
            for (size_t i = 0; i < text.size(); i++)
                drawGlyph(rgb, w, h, f, scale, x + (int)i * adv, y, (unsigned char)text[i], sr, sg, sb,
                          strength * t.w, t.dx, t.dy);
    }
    for (size_t i = 0; i < text.size(); i++)
        drawGlyph(rgb, w, h, f, scale, x + (int)i * adv, y, (unsigned char)text[i], r, g, b, 1.0, 0, 0);
}

inline double regionLuma(const std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int x, int y, int rw, int rh);

// Same halo pipeline, but each glyph samples the background under its own cell. A line that
// crosses a light/dark boundary therefore stays readable instead of inheriting one wrong
// polarity from the whole block.
inline void drawTextAuto(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, const std::string& text, int x, int y,
                         int px, const std::array<uint8_t, 3>& lightInk, const std::array<uint8_t, 3>& darkInk,
                         const std::array<uint8_t, 3>& lightHalo, const std::array<uint8_t, 3>& darkHalo,
                         double strength) {
    FaceRef f = pickFace(px);
    double scale = (double)px / f.face->size;
    int adv = std::max(1, (int)std::lround(f.face->advance * scale));
    int cw = std::max(1, (int)std::lround(f.face->cellW * scale));
    int ch = std::max(1, (int)std::lround(f.face->cellH * scale));
    std::vector<bool> onDark(text.size(), false);
    for (size_t i = 0; i < text.size(); i++)
        onDark[i] = regionLuma(rgb, w, h, x + (int)i * adv, y, cw, ch) < 0.5;
    if (strength > 0) {
        struct Tap { int dx, dy; double w; };
        static const Tap taps[] = {
            {-2,  0, 0.09}, { 2,  0, 0.09}, { 0, -2, 0.09}, { 0,  2, 0.09},
            {-1, -1, 0.11}, { 1, -1, 0.11}, {-1,  1, 0.11}, { 1,  1, 0.11},
            {-1,  0, 0.12}, { 1,  0, 0.12}, { 0, -1, 0.12}, { 0,  1, 0.12},
        };
        for (size_t i = 0; i < text.size(); i++) {
            const auto& halo = onDark[i] ? darkHalo : lightHalo;
            for (const Tap& t : taps)
                drawGlyph(rgb, w, h, f, scale, x + (int)i * adv, y, (unsigned char)text[i], halo[0], halo[1],
                          halo[2], strength * t.w, t.dx, t.dy);
        }
    }
    for (size_t i = 0; i < text.size(); i++) {
        const auto& ink = onDark[i] ? darkInk : lightInk;
        drawGlyph(rgb, w, h, f, scale, x + (int)i * adv, y, (unsigned char)text[i], ink[0], ink[1], ink[2], 1.0, 0, 0);
    }
}

inline void drawTextRight(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, const std::string& text, int right,
                          int y, int px, uint8_t r, uint8_t g, uint8_t b) {
    FaceRef f = pickFace(px);
    double scale = (double)px / f.face->size;
    int x = right - (int)std::lround(textWidth(text, f, scale));
    drawText(rgb, w, h, text, x, y, px, r, g, b, r, g, b, 0.0);
}

inline void stampLogo(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int dx, int dy, int dw, int dh, uint8_t ir,
                      uint8_t ig, uint8_t ib, double alpha, bool keepBrand) {
    const Logo& l = logo();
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
                // Colour mask: VK red is identity, never something to invert.
                bool brand = s[0] > 90 && (double)s[0] > (double)s[1] * 1.25 &&
                             (double)s[0] > (double)s[2] * 1.15;
                uint8_t r = keepBrand && brand ? 172 : ir;
                uint8_t g = keepBrand && brand ? 22 : ig;
                uint8_t b = keepBrand && brand ? 44 : ib;
                double ca = s[3] / 255.0 * a[k] * alpha;
                if (ca > 0.002) blend(rgb, w, h, dx + x, dy + y, r, g, b, ca);
            }
        }
    }
}

inline void drawStripLogo(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int dx, int dy, int dw, int dh) {
    const Logo& l = stripLogo();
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
            // Accumulate first, then blend once: four sequential blends of the same pixel
            // multiply (1-a) four times, so an opaque black field never fully covers the
            // light strip and leaves a visible checkerboard.
            double ar = 0, ag = 0, ab = 0, aa = 0;
            for (int k = 0; k < 4; k++) {
                const uint8_t* s = &l.rgba[((size_t)py[k] * l.w + px[k]) * 4];
                bool brand = s[0] > 90 && (double)s[0] > (double)s[1] * 1.25 &&
                             (double)s[0] > (double)s[2] * 1.15;
                double r = brand ? 172 : s[0], g = brand ? 22 : s[1], b = brand ? 44 : s[2];
                double ca = s[3] / 255.0 * a[k];
                ar += r * ca; ag += g * ca; ab += b * ca; aa += ca;
            }
            if (aa > 0.002) blend(rgb, w, h, dx + x, dy + y, byte(ar / aa), byte(ag / aa), byte(ab / aa), aa);
        }
    }
}

inline void drawLogo(std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int dx, int dy, int dw, int dh, uint8_t ir,
                     uint8_t ig, uint8_t ib, uint8_t sr, uint8_t sg, uint8_t sb, double strength) {
    if (strength > 0) {
        struct Tap { int dx, dy; double w; };
        static const Tap taps[] = {
            {-2,  0, 0.09}, { 2,  0, 0.09}, { 0, -2, 0.09}, { 0,  2, 0.09},
            {-1, -1, 0.11}, { 1, -1, 0.11}, {-1,  1, 0.11}, { 1,  1, 0.11},
            {-1,  0, 0.12}, { 1,  0, 0.12}, { 0, -1, 0.12}, { 0,  1, 0.12},
        };
        for (const Tap& t : taps)
            stampLogo(rgb, w, h, dx + t.dx, dy + t.dy, dw, dh, sr, sg, sb, strength * t.w, false);
    }
    stampLogo(rgb, w, h, dx, dy, dw, dh, ir, ig, ib, 1.0, true);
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
    constexpr double kAspect = 285.0 / 48.0;

    if (s.style == Spec::Style::Frame) {
        // Camera-style bottom strip: brand + co-brand badge on the left, parameters
        // right-aligned. Fixed light bar, like the vivo/Zeiss stamp, not an inset border.
        int band = std::max(18, (int)std::lround(h * 0.055));
        band = std::min(band, std::max(18, (int)h / 3));
        const int top = (int)h - band;
        const int pad = std::max(8, (int)std::lround(band * 0.22));
        const uint8_t ir = 27, ig = 27, ib = 28;
        const uint8_t ar = 61, ag = 98, ab = 117;

        detail::fillRect(rgb, w, h, 0, top, (int)w, band, 247, 247, 244);
        detail::fillRect(rgb, w, h, 0, top, (int)w, 1, ar, ag, ab, 0.6);

        const int logoH = std::max(14, (int)std::lround(band * 0.70));
        const int logoW = std::min((int)w - pad * 2, (int)std::lround(logoH * 260.0 / 66.0));
        detail::drawStripLogo(rgb, w, h, pad, top + (band - logoH) / 2, logoW, logoH);

        int px = std::max(8, (int)std::lround(band * 0.26));
        detail::FaceRef f = detail::pickFace(px);
        double scale = (double)px / f.face->size;
        int cursor = pad + logoW + pad;

        const int right = (int)w - pad;
        double textMax = right - cursor - std::max(6, (int)std::lround(px * 0.4));
        while (px > 8 && std::max(detail::textWidth(line1, f, scale), detail::textWidth(line2, f, scale)) > textMax) {
            px--;
            f = detail::pickFace(px);
            scale = (double)px / f.face->size;
            textMax = right - cursor - std::max(6, (int)std::lround(px * 0.4));
        }
        line1 = detail::fitLine(line1, f, scale, textMax);
        line2 = detail::fitLine(line2, f, scale, textMax);
        const int lh = std::max(8, (int)std::lround(px * 1.25));
        const int innerGap = std::max(1, (int)std::lround(px * 0.1));
        const int textY = top + std::max(2, (band - (lh * 2 + innerGap)) / 2);
        detail::drawTextRight(rgb, w, h, line1, right, textY, px, ir, ig, ib);
        detail::drawTextRight(rgb, w, h, line2, right, textY + lh, px, ar, ag, ab);
        return;
    }

    // Corner layout: shadow (default) and invert share geometry, differ in palette and halo.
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
    line1 = detail::fitLine(line1, f, scale, maxW);
    line2 = detail::fitLine(line2, f, scale, maxW);
    const int lh = std::max(5, (int)std::lround(px * 1.3));
    int logoH = std::max(7, (int)std::lround(px * 1.35));
    int logoW = (int)std::lround(logoH * kAspect);
    if (logoW > maxW) {
        logoW = maxW;
        logoH = std::max(7, (int)std::lround(logoW / kAspect));
    }
    const int gap = std::max(1, (int)std::lround(px * 0.45));
    const int blockH = logoH + gap + lh * 2;
    const int x = pad;
    const int y = std::max(0, (int)h - pad - blockH);
    const bool darkLogo = detail::regionLuma(rgb, w, h, x - px / 3, y - px / 3, logoW + px, logoH + px) < 0.5;

    const std::array<uint8_t, 3> onLightInk{11, 11, 12}, onDarkInk{255, 255, 255};
    const std::array<uint8_t, 3> onLightAccent{61, 98, 117}, onDarkAccent{168, 200, 216};
    const std::array<uint8_t, 3> onLightHalo{255, 255, 255}, onDarkHalo{11, 11, 12}, blackHalo{0, 0, 0};
    const bool shadow = s.style == Spec::Style::Shadow;
    const std::array<uint8_t, 3>& haloLight = shadow ? blackHalo : onLightHalo;
    const std::array<uint8_t, 3>& haloDark = shadow ? blackHalo : onDarkHalo;
    // Shadow keeps a clearly visible dark halo; invert is pure contrast with no outline.
    const double strength = shadow ? 0.55 : 0.0;

    // Sample every glyph against untouched pixels. The logo sits above the text rows and
    // never overlaps them, so draw order does not affect the measurements.
    detail::drawTextAuto(rgb, w, h, line1, x, y + logoH + gap, px, onLightInk, onDarkInk, haloLight, haloDark,
                         strength);
    detail::drawTextAuto(rgb, w, h, line2, x, y + logoH + gap + lh, px, onLightAccent, onDarkAccent, haloLight,
                         haloDark, strength);
    const auto& li = darkLogo ? onDarkInk : onLightInk;
    const auto& lhalo = darkLogo ? haloDark : haloLight;
    detail::drawLogo(rgb, w, h, x, y, logoW, logoH, li[0], li[1], li[2], lhalo[0], lhalo[1], lhalo[2], strength);
}

}  // namespace ofc::sdxl::watermark
