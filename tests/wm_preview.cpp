// Offline preview for the burned-in watermark: renders the three styles onto a synthetic
// backdrop and dumps PPM, so the layout can be inspected without a GPU run.
#include "Modules/Diffusion/Watermark.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using ofc::sdxl::watermark::apply;
using ofc::sdxl::watermark::Spec;

static void writePpm(const std::string& path, const std::vector<uint8_t>& rgb, uint32_t w, uint32_t h) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fprintf(f, "P6\n%u %u\n255\n", w, h);
    std::fwrite(rgb.data(), 1, (size_t)3 * w * h, f);
    std::fclose(f);
}

// A busy-ish backdrop: sky gradient on top, textured dark band at the bottom, plus a bright
// centre blob so both the dark-on-light and light-on-dark paths get exercised.
static std::vector<uint8_t> backdrop(uint32_t w, uint32_t h) {
    std::vector<uint8_t> v((size_t)3 * w * h);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const double fx = (double)x / w, fy = (double)y / h;
            const double n = std::sin(fx * 41.0) * std::cos(fy * 27.0) * 12.0;
            double r, g, b;
            if (fy < 0.62) {
                r = 120 + 90 * fy + n;
                g = 150 + 70 * fy + n;
                b = 190 + 40 * fy + n;
            } else {
                const double t = (fy - 0.62) / 0.38;
                r = 44 - 18 * t + n;
                g = 40 - 14 * t + n;
                b = 46 - 12 * t + n;
            }
            const double dx = fx - 0.5, dy = fy - 0.42;
            const double d = std::sqrt(dx * dx + dy * dy);
            if (d < 0.22) {
                const double s = 1.0 - d / 0.22;
                r += 120 * s;
                g += 110 * s;
                b += 90 * s;
            }
            auto cl = [](double c) { return (uint8_t)std::max(0.0, std::min(255.0, c)); };
            const size_t o = ((size_t)y * w + x) * 3;
            v[o + 0] = cl(r);
            v[o + 1] = cl(g);
            v[o + 2] = cl(b);
        }
    }
    return v;
}

// Nearest-neighbour zoom of a region, for looking at sub-pixel detail on the mark.
static void writeZoom(const std::string& path, const std::vector<uint8_t>& rgb, uint32_t w, uint32_t h, int rx, int ry,
                      int rw, int rh, int z) {
    if (rx < 0 || ry < 0 || rx + rw > (int)w || ry + rh > (int)h) return;
    std::vector<uint8_t> out((size_t)3 * rw * z * rh * z);
    for (int y = 0; y < rh * z; y++) {
        for (int x = 0; x < rw * z; x++) {
            const size_t src = ((size_t)(ry + y / z) * w + (uint32_t)(rx + x / z)) * 3;
            const size_t dst = ((size_t)y * rw * z + (size_t)x) * 3;
            out[dst + 0] = rgb[src + 0];
            out[dst + 1] = rgb[src + 1];
            out[dst + 2] = rgb[src + 2];
        }
    }
    writePpm(path, out, (uint32_t)(rw * z), (uint32_t)(rh * z));
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    const uint32_t w = 1280, h = 832;

    struct Case {
        const char* name;
        Spec::Style style;
        uint32_t w, h;
    } cases[] = {
        {"wm_shadow", Spec::Style::Shadow, 1280, 832},
        {"wm_invert", Spec::Style::Invert, 1280, 832},
        {"wm_frame", Spec::Style::Frame, 1280, 832},
        {"wm_frame_small", Spec::Style::Frame, 640, 640},
        {"wm_shadow_small", Spec::Style::Shadow, 512, 512},
    };

    for (const Case& c : cases) {
        std::vector<uint8_t> img = backdrop(c.w, c.h);
        Spec s;
        s.width = c.w;
        s.height = c.h;
        s.steps = 30;
        s.seed = 987654321;
        s.model = "wai_illustrious_v120";
        s.style = c.style;
        apply(img, c.w, c.h, s);
        writePpm(dir + "/" + c.name + ".ppm", img, c.w, c.h);
        if (c.style == Spec::Style::Frame) {
            const int band = std::max(18, (int)std::lround(c.h * 0.055));
            const int ry = (int)c.h - band - 2 < 0 ? 0 : (int)c.h - band - 2;
            const int rh = std::min<int>((int)c.h - ry, band + 4);
            writeZoom(dir + "/" + c.name + "_zoom.ppm", img, c.w, c.h, 0, ry, std::min<int>((int)c.w, 300), rh, 4);
        } else {
            writeZoom(dir + "/" + c.name + "_zoom.ppm", img, c.w, c.h, 0, (int)c.h - 90, 260, 90, 4);
        }
        std::printf("%s %ux%u\n", c.name, c.w, c.h);
    }
    return 0;
}
