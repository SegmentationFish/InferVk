// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
// Command line front end. Everything here maps argv onto GenParams and prints human output;
// the image itself is produced by sdxl::run(), the same call the HTTP bridge makes.
#include "Modules/Core/Console.hpp"
#include "Modules/Diffusion/Eval.hpp"
#include "Modules/Diffusion/GenParams.hpp"
#include "Modules/Diffusion/ModelSet.hpp"
#include "infervk_product.h"
#include "Modules/Diffusion/Krea2.hpp"
#include "Modules/Diffusion/Krea2Te.hpp"
#include "Modules/Diffusion/Moss.hpp"
#include "Modules/Diffusion/Flux2Vae.hpp"
#include "Modules/Diffusion/ThreeD.hpp"
#include "Modules/Diffusion/WanVae.hpp"
#include "Modules/GPU/gpu_ops.hpp"
#include "Modules/GPU/vk_engine.hpp"
#include "Modules/Lm/LmModel.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace ofc::sdxl;

namespace fs = std::filesystem;

// Version, codename, stage, flare and ash come from infervk_product.h, which
// cmake/Product.cmake renders out of VERSIONING.md. No version number is written by hand here.
static const char* kLicense = "AGPL-3.0-only";

// Ctrl+C used to kill the process with several GB of device memory live, which makes the WDDM
// driver tear the context down mid-command and the display reset (black screen for seconds).
// Catch it, let the sampler stop at the next safe point and release everything in order.
static volatile std::sig_atomic_t gStop = 0;
static void onSignal(int) { gStop = 1; }

static void usageImage() {
    std::printf(
        "InferVK %s - image backend (SDXL text-to-image on the Vulkan compute engine)\n"
        "\n"
        "usage:\n"
        "  infervk image \"<prompt>\" [options]        generate an image\n"
        "  infervk image -m <model-dir> \"<prompt>\"   point at a model folder instead\n"
        "  infervk image --decode <latent.bin> --vae <vae>  decode a saved latent (VAE only)\n"
        "  infervk image --meta <image.png>           print embedded generation parameters\n"
        "  infervk image --line <image.png> [-m <dir>]  print a runnable command from metadata\n"
        "  infervk image --models                     list what a model folder contains\n"
        "  infervk image --probe-3d <dir>             identify a native 3D model package (no GPU)\n"
        "\n"
        "model:\n"
        "  -m, --model-dir <dir>   folder with unet/ text_encoder/ text_encoder_2/ vae/ tokenizer*/\n"
        "  --unet <file>           UNet: .gguf or .safetensors (diffusers or full checkpoint)\n"
        "  --te1/--te2 <file>      CLIP-L / CLIP-G components or one shared checkpoint\n"
        "  --vae <file>            VAE safetensors (fp16/bf16/fp32)\n"
        "  --tok/--tok2 <dir>      tokenizer folders holding vocab.json + merges.txt\n"
"  --taesd <file>          optional tiny decoder\n"
"  --arch auto|sd15|sdxl|flux|zimage|moss  architecture (auto detects it from -m <dir>)\n"
"  --arch moss             MOSS-Image: --dit <MOSS-Image.gguf> --qwen <Qwen3.5.gguf> --vae <flux2_vae>\n"
"  --box x1,y1,x2,y2       MOSS layout box in output pixels, top-left origin (repeatable)\n"
"  --box-label <s>         label for the most recent --box (object | text | ...; default object)\n"
"  --box-caption <s>       caption for the most recent --box\n"
"  --box-text <s>          literal text for the most recent --box (implies label text)\n"
"  --layout-caption <s>    layout summary.caption (default: --prompt)\n"
"  --layout-meta a,b       layout summary.meta tags\n"
"  --layout <json|file>    ready-made layout JSON prompt (overrides --box / --prompt)\n"
"  --resume <ckpt.json>    continue a saved MOSS latent (also accepts .f32 or a prefix)\n"
"  --checkpoint <file>     checkpoint JSON path (default: next to --out, e.g. out.ckpt.json)\n"
"  --task-id <id>          task id stored in the checkpoint (generated when omitted)\n"
"  --checkpoint-every N    save latent + metadata every N completed steps\n"
"  --stop-after N          pause once N steps are done (resume later with --resume)\n"
"  --ip-adapter <file>     MOSS image prompt adapter (image_proj.proj.weight [tokens*4096,1024])\n"
"  --ip-emb <file>         precomputed 1024-float CLIP image embedding for --ip-adapter\n"
"  --ip-scale <f>          image prompt strength (default 0.6)\n"
"  --arch flux             FLUX.1 / Krea: --dit <dit.safetensors> --t5 <t5> --t5-tok <spiece.model>\n"
"                          --te1 <clip-l> --clip-tok <dir> --vae <ae> (or --dit alone implies flux)\n"
"  --dit <file.safetensors>  FLUX DiT checkpoint (sharded -of-0000N names are auto-collected)\n"
"  --t5 <file>             T5-XXL text encoder for FLUX (fp8 shards supported)\n"
"  --t5-tok <file>         T5 sentencepiece model (spiece.model)\n"
"  --clip-tok <dir>        CLIP-L tokenizer folder for FLUX / SDXL\n"
"  --guidance <f>          FLUX distilled guidance embedding (default 3.5; use --cfg 1)\n"
"  --flow-shift <f>        override the rectified-flow sigma shift (FLUX derives it from tokens/steps)\n"
"  --arch zimage           Z-Image-Turbo: --unet <transformer.gguf> --qwen <Qwen3.gguf> --vae <ae>\n"
"                          (defaults to 9 steps and CFG 1; override with --steps/--cfg)\n"
"  --qwen <file.gguf>      Qwen3/Qwen3.5 GGUF text encoder for Z-Image / MOSS\n"
"  --weights-host          keep UNet weights in host memory (PCIe-streamed): slower steps,\n"
        "                          but VRAM only holds activations -- use for 768x1024+ canvases\n"
        "  --lora <file[:strength]>  merge a LoRA safetensors into the Q8 UNet at load; repeatable\n"
        "  --lora-scale <f>        strength for the most recent --lora (default 1.0)\n"
        "  --ip-adapter <file>     IP-Adapter SDXL safetensors (image_proj.* + ip_adapter.*)\n"
        "  --ip-image <image>      reference image for the IP-Adapter (PNG or PPM)\n"
        "  --ip-scale <f>          IP-Adapter strength (default 0.6; 0 disables the branch)\n"
        "  --ip-encoder <file>     CLIP ViT-H/14 image tower; auto-detected next to the adapter\n"
        "  --list-models <dir>     print how a folder is classified and exit\n"
        "  --probe-3d <dir>        report Step1X-3D / Hunyuan3D 2.1 / Omni / Direct3D-V3 layout\n"
        "                          (header-only; no sampling yet)\n"
        "\n"
        "sampler:\n"
        "  --prompt <text>         prompt (or give it as the first positional argument)\n"
        "  --neg <text>            negative prompt\n"
        "  --steps <n>             sampler steps (default 20)\n"
        "  --cfg <f>               guidance scale (default 7.5; 3.0 recommended for v-pred)\n"
        "  --seed <n>              noise seed (default: random each run)\n"
        "  --prompts <file>        one prompt per line; the UNet stays loaded across the batch\n"
        "  --sampler <name>        euler | euler_a | heun | lms | dpm2 | dpm2_a | dpmpp_2m | dpmpp_2s_a | ddim\n"
        "                          (default euler; heun/dpm2/dpm2_a use 2 model evals per step)\n"
        "  --spacing <s>           leading | trailing (SDXL checkpoints use trailing)\n"
        "  --vpred                 v-prediction sampling\n"
        "  --zsnr                  zero terminal SNR schedule\n"
        "  --rescale <f>           CFG rescale, 0..1 (0 = off)\n"
        "  --dynthresh             dynamic thresholding of x0\n"
        "  --eta <f>               ancestral noise strength (euler_a only)\n"
        "\n"
        "canvas:\n"
        "  --size <n | WxH>        square edge, or width x height (multiple of 8; default 512)\n"
        "  --width/--height <n>    non-square canvas\n"
        "  --init <image>          img2img seed image (PNG or PPM), VAE-encoded into the latent\n"
        "  --denoise <f>           img2img strength, 0..1 (default 0.75 with --init)\n"
        "  --crop <x,y,w,h>        region of the seed image to use\n"
        "  --mask <image>          inpaint mask (white = repaint); needs --init\n"
        "  --unet-q8               encode safetensors UNet weights to Q8_0 (fits fp32 SD1.5 on 8 GB)\n"
        "  --mask-feather <n>      mask edge feather in latent px (default 8, 0 = hard)\n"
        "  --mask-invert           black means repaint\n"
        "  --roundtrip             encode the seed image and decode it back, no sampling\n"
        "                          (prints PSNR; the check that the VAE pair agrees)\n"
        "\n"
        "output:\n"
        "  --out <file>            .png (default infervk.png) or .ppm\n"
        "  --png-compress <n>      1 = compressed (default), 0 = stored\n"
        "  --no-vae                stop after sampling and write only the latent\n"
        "  --latent-out <file>     latent path (default infervk_latent.bin)\n"
        "  --no-latent             do not write the latent\n"
        "  --no-info               do not embed the parameters into the PNG\n"
        "  --no-watermark          export without the burned-in engine mark\n"
        "  --wm-style <name>       shadow (default), invert or frame\n"
        "  --meta <image.png>      print the metadata embedded in a generated PNG (no GPU)\n"
        "  --line <image.png>      print a runnable InferVK command from the PNG (pass -m to resolve the model)\n"
        "\n"
        "runtime:\n"
        "  --spv <dir>             shader directory (auto-discovered, compiled to AppData on first use)\n"
        "  --param-mb <n>          UNet weight arena in MB (default: from the file size)\n"
        "  --step-mb/--scratch-mb <n>     arena sizes in MB\n"
        "  --vstep-mb <n>                VAE decode arena in MB (overrides the auto budget)\n"
        "  --vae-tile <n>          decode the VAE in n-latent-px tiles (0 = auto: full up to 896²)\n"
        "  --vae-overlap <n>       tile overlap in latent px (default 8)\n"
        "  --hires <f>             post-decode bicubic upscale (1 = off, 2 = 2x output)\n"
        "  --hires-denoise <d>     with --hires: latent upscale + tiled image-to-image re-denoise\n"
        "                          at strength d (0 = plain bicubic, 0.3-0.4 recommended)\n"
        "  -v, --verbose           print timing detail\n"
        "  --check                 report device, heaps and canvas suggestions\n"
        "  --bench                 --check plus bandwidth and GEMM benchmarks\n"
        "  --textcheck/--clipdbg/--unetdbg/--dbgstage/--probe/--probe-x/--probe-t   debug hooks\n"
        "  --ip-check              load the image tower + adapter, print the embedding stats, exit\n"
        "  -h, --help              this text\n"
        "  --version               version\n"
        "\n"
        "env: OFC_KERNEL_PROFILE=1 per-kernel GPU table on stderr\n"
        "\n"
        "example:\n"
        "  infervk -m models/noobai \"sunflower field, masterpiece\" --vpred --spacing trailing \\\n"
        "    --steps 28 --cfg 3.0 --size 768 --neg \"worst quality, lowres\"\n",
        INFERVK_VERSION_DIAL);
    std::printf("\nlicense: %s (free software, no warranty)\n", kLicense);
}

// Prompt guess: the whole argv order is preserved, the first non-flag token is the prompt.
static bool isFlag(const std::string& a) { return !a.empty() && a[0] == '-'; }

struct Parsed {
    GenParams p;
    bool help = false, version = false, listModels = false;
    bool check = false, bench = false, ipCheck = false, probe3d = false;
    std::string listDir, probe3dDir;
    std::string decodeIn;
    std::string metaIn;
    std::string lineIn;
    int verbose = 0;
    std::string err;
};

static bool need(int i, int argc, const char* flag, Parsed& out) {
    if (i + 1 < argc) return true;
    out.err = std::string(flag) + " needs a value";
    return false;
}

static bool parseBoxCoords(const std::string& spec, ofc::sdxl::MossBox& b) {
    float v[4];
    char extra;
    if (std::sscanf(spec.c_str(), "%f,%f,%f,%f%c", &v[0], &v[1], &v[2], &v[3], &extra) != 4) return false;
    b.x1 = v[0]; b.y1 = v[1]; b.x2 = v[2]; b.y2 = v[3];
    return true;
}

static std::string readLayoutArg(const std::string& v) {
    if (!v.empty() && v[0] == '{') return v;
    std::ifstream f(v, std::ios::binary);
    if (!f) return v;
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    return s;
}

static Parsed parseArgs(int argc, char** argv) {
    Parsed o;
    GenParams& p = o.p;
    p.models.modelDir = "";
    p.steps = 20;
    p.cfg = 7.5f;
    p.width = 512;
    p.pngCompress = 1;
    bool stepsGiven = false, cfgGiven = false;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&]() -> std::string { return argv[i + 1]; };
        if (a == "-h" || a == "--help") {
            o.help = true;
        } else if (a == "--version" || a == "-V") {
            o.version = true;
        } else if (a == "--check") {
            o.check = true;
        } else if (a == "--bench") {
            o.check = true;
            o.bench = true;
        } else if (a == "-m" || a == "--model-dir") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.modelDir = val();
            i++;
        } else if (a == "--unet") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.unet = val();
            i++;
        } else if (a == "--te1") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.te1 = val();
            i++;
        } else if (a == "--te2") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.te2 = val();
            i++;
        } else if (a == "--vae") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.vae = val();
            i++;
        } else if (a == "--arch") {
            if (!need(i, argc, a.c_str(), o)) break;
            std::string v = val();
            i++;
            if (v == "flux" || v == "flux1" || v == "dit" || v == "3")
                p.arch = 3;
            else if (v == "zimage" || v == "z-image" || v == "z-image-turbo" || v == "4")
                p.arch = 4;
            else if (v == "moss" || v == "moss-image" || v == "moss_image" || v == "5")
                p.arch = 5;
            else if (v == "auto" || v == "0")
                p.arch = 0;
            else if (v == "sd15" || v == "1")
                p.arch = 1;
            else if (v == "sdxl" || v == "2")
                p.arch = 2;
            else {
                std::fprintf(stderr, "error: --arch expects auto|sd15|sdxl|flux|zimage|moss\n");
                std::exit(2);
            }
        } else if (a == "--dit") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.dit = val();
            p.arch = 3;
            i++;
        } else if (a == "--t5") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.t5 = val();
            i++;
        } else if (a == "--t5-tok") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.t5tok = val();
            i++;
        } else if (a == "--clip-tok") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.clipTok = val();
            i++;
        } else if (a == "--qwen") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.qwen = val();
            i++;
        } else if (a == "--ae") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.vae = val();
            i++;
        } else if (a == "--guidance") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.guidance = (float)std::atof(val().c_str());
            i++;
        } else if (a == "--flow-shift") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.flowShift = (float)std::atof(val().c_str());
            i++;
        } else if (a == "--vae-scale") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.vaeScale = (float)std::atof(val().c_str());
            i++;
        } else if (a == "--vae-shift") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.vaeShift = (float)std::atof(val().c_str());
            i++;
        } else if (a == "--weights-host") {
            // UNet weights live in host memory; the GPU streams them over PCIe each step.
            // Slower per step, but VRAM only holds activations -- what big canvases need.
            p.weightsHost = true;
        } else if (a == "--tok") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.tok1 = val();
            i++;
        } else if (a == "--tok2") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.tok2 = val();
            i++;
        } else if (a == "--lora") {
            // repeatable; each spec is "path" or "path:strength"
            {
                GenParams::LoraSpec ls;
                ls.path = val();
                size_t c = ls.path.rfind(':');
                if (c != std::string::npos && c > 1) {
                    std::string tail = ls.path.substr(c + 1);
                    char* end = nullptr;
                    float f = std::strtof(tail.c_str(), &end);
                    if (end && *end == '\0' && end != tail.c_str()) {
                        ls.scale = f;
                        ls.path.resize(c);
                    }
                }
                p.loras.push_back(ls);
            }
        } else if (a == "--lora-scale") {
            // applies to the most recent --lora (single-LoRA compatibility)
            if (!p.loras.empty()) p.loras.back().scale = std::strtof(val().c_str(), nullptr);
        } else if (a == "--ip-adapter") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.ipAdapter = val();
            i++;
        } else if (a == "--ip-image") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.ipImage = val();
            i++;
        } else if (a == "--ip-scale") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.ipScale = std::strtof(val().c_str(), nullptr);
            i++;
        } else if (a == "--ip-encoder") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.ipEncoder = val();
            i++;
        } else if (a == "--taesd") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.models.taesd = val();
            i++;
        } else if (a == "--list-models") {
            if (!need(i, argc, a.c_str(), o)) break;
            o.listModels = true;
            o.listDir = val();
            i++;
        } else if (a == "--probe-3d") {
            if (!need(i, argc, a.c_str(), o)) break;
            o.probe3d = true;
            o.probe3dDir = val();
            i++;
        } else if (a == "--models") {
            o.listModels = true;
        } else if (a == "--prompt") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.prompt = val();
            i++;
        } else if (a == "--neg" || a == "--negative") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.negative = val();
            i++;
        } else if (a == "--box") {
            if (!need(i, argc, a.c_str(), o)) break;
            ofc::sdxl::MossBox b;
            if (!parseBoxCoords(val(), b)) {
                o.err = "--box expects x1,y1,x2,y2 (pixels, top-left origin)";
                break;
            }
            p.boxes.push_back(b);
            i++;
        } else if (a == "--box-label") {
            if (!need(i, argc, a.c_str(), o)) break;
            if (p.boxes.empty()) { o.err = "--box-label needs a preceding --box"; break; }
            p.boxes.back().label = val();
            p.boxes.back().labelSet = true;
            i++;
        } else if (a == "--box-caption") {
            if (!need(i, argc, a.c_str(), o)) break;
            if (p.boxes.empty()) { o.err = "--box-caption needs a preceding --box"; break; }
            p.boxes.back().caption = val();
            i++;
        } else if (a == "--box-text") {
            if (!need(i, argc, a.c_str(), o)) break;
            if (p.boxes.empty()) { o.err = "--box-text needs a preceding --box"; break; }
            p.boxes.back().text = val();
            p.boxes.back().hasText = true;
            if (!p.boxes.back().labelSet) p.boxes.back().label = "text";
            i++;
        } else if (a == "--layout-caption") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.layoutCaption = val();
            i++;
        } else if (a == "--layout-meta") {
            if (!need(i, argc, a.c_str(), o)) break;
            std::stringstream ss(val());
            std::string item;
            while (std::getline(ss, item, ','))
                if (!item.empty()) p.layoutMeta.push_back(item);
            i++;
        } else if (a == "--layout") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.layoutJson = readLayoutArg(val());
            i++;
        } else if (a == "--resume") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.resumeFrom = val();
            i++;
        } else if (a == "--checkpoint") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.checkpointPath = val();
            i++;
        } else if (a == "--task-id") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.taskId = val();
            i++;
        } else if (a == "--checkpoint-every") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.checkpointEvery = std::atoi(val().c_str());
            i++;
        } else if (a == "--stop-after") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.stopAfter = std::atoi(val().c_str());
            p.stopAfterGiven = true;
            i++;
        } else if (a == "--ip-adapter") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.ipAdapter = val();
            i++;
        } else if (a == "--ip-emb") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.ipEmb = val();
            i++;
        } else if (a == "--ip-scale") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.ipScale = std::atof(val().c_str());
            i++;
        } else if (a == "--steps") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.steps = std::atoi(val().c_str());
            stepsGiven = true;
            i++;
        } else if (a == "--cfg" || a == "--scale") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.cfg = std::strtof(val().c_str(), nullptr);
            cfgGiven = true;
            i++;
        } else if (a == "--rescale") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.rescale = std::strtof(val().c_str(), nullptr);
            i++;
        } else if (a == "--eta") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.eta = std::strtof(val().c_str(), nullptr);
            i++;
        } else if (a == "--denoise" || a == "--strength") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.denoise = std::strtof(val().c_str(), nullptr);
            i++;
        } else if (a == "--size") {
            if (!need(i, argc, a.c_str(), o)) break;
            unsigned w = 0, h = 0;
            if (std::sscanf(val().c_str(), "%ux%u", &w, &h) == 2) {
                p.width = w;
                p.height = h;
            } else {
                p.width = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
                p.height = 0;
            }
            i++;
        } else if (a == "--width") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.width = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            i++;
        } else if (a == "--height") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.height = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            i++;
        } else if (a == "--seed") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.seed = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            p.seedGiven = true;
            i++;
        } else if (a == "--device") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.device = std::atoi(val().c_str());
            i++;
        } else if (a == "--prompts") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.promptsFile = val();
            i++;
        } else if (a == "--sampler") {
            if (!need(i, argc, a.c_str(), o)) break;
            if (!samplerFromName(val(), p.sampler))
                o.err = "unknown sampler '" + val() +
                        "' (euler, euler_a, heun, lms, dpm2, dpm2_a, dpmpp_2m, dpmpp_2s_a, ddim)";
            i++;
        } else if (a == "--spacing") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.spacing = val();
            i++;
        } else if (a == "--vpred" || a == "--v-pred") {
            p.vpred = true;
        } else if (a == "--zsnr") {
            p.zsnr = true;
        } else if (a == "--dynthresh") {
            p.dynthresh = true;
        } else if (a == "--init") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.initImage = val();
            p.useInit = true;
            p.denoise = 0.75f;
            i++;
        } else if (a == "--mask") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.maskImage = val();
            i++;
        } else if (a == "--mask-feather") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.maskFeather = (uint32_t)std::max(0, std::atoi(val().c_str()));
            i++;
        } else if (a == "--unet-q8") {
            p.unetQ8 = true;
        } else if (a == "--mask-invert") {
            p.maskInvert = true;
        } else if (a == "--roundtrip") {
            p.roundtrip = true;
            p.useInit = true;
        } else if (a == "--crop") {
            if (!need(i, argc, a.c_str(), o)) break;
            unsigned x = 0, y = 0, w = 0, h = 0;
            if (std::sscanf(val().c_str(), "%u,%u,%u,%u", &x, &y, &w, &h) != 4) {
                o.err = "--crop expects x,y,w,h";
            } else {
                p.crop = Rect{x, y, w, h};
            }
            i++;
        } else if (a == "--out" || a == "-o") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.outPath = val();
            i++;
        } else if (a == "--png-compress") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.pngCompress = std::atoi(val().c_str()) ? 1 : 0;
            i++;
        } else if (a == "--no-vae") {
            p.noVae = true;
        } else if (a == "--latent-out") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.latentOut = val();
            i++;
        } else if (a == "--no-latent") {
            p.saveLatent = false;
        } else if (a == "--no-info") {
            p.infoOut = false;
        } else if (a == "--no-watermark") {
            p.watermark = false;
        } else if (a == "--wm-style") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.watermarkStyle = val();
            i++;
        } else if (a == "--decode") {
            if (!need(i, argc, a.c_str(), o)) break;
            o.decodeIn = val();
            i++;
        } else if (a == "--meta") {
            if (!need(i, argc, a.c_str(), o)) break;
            o.metaIn = val();
            i++;
        } else if (a == "--line" || a == "--cmd") {
            if (!need(i, argc, a.c_str(), o)) break;
            o.lineIn = val();
            i++;
        } else if (a == "--spv") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.spvDir = val();
            i++;
        } else if (a == "--param-mb") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.paramMb = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            i++;
        } else if (a == "--step-mb") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.stepMb = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            i++;
        } else if (a == "--scratch-mb") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.scratchMb = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            i++;
        } else if (a == "--vstep-mb") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.vStepMb = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            i++;
        } else if (a == "--vae-tile") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.vaeTile = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            i++;
        } else if (a == "--vae-overlap") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.vaeOverlap = (uint32_t)std::strtoul(val().c_str(), nullptr, 10);
            i++;
        } else if (a == "--hires") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.hires = (float)std::atof(val().c_str());
            if (p.hires < 1.0f || p.hires > 4.0f) o.err = "--hires expects 1.0 .. 4.0";
            i++;
        } else if (a == "--hires-denoise") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.hiresRefine = (float)std::atof(val().c_str());
            if (p.hiresRefine < 0.0f || p.hiresRefine > 1.0f) o.err = "--hires-denoise expects 0 .. 1";
            i++;
        } else if (a == "--lat-in") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.initImage = val();
            i++;
        } else if (a == "--emb-cond" || a == "--emb-uncond" || a == "--emb-pool" || a == "--emb-poolu") {
            if (!need(i, argc, a.c_str(), o)) break;
            std::string v = val();
            if (a == "--emb-cond") p.embCondFile = v;
            else if (a == "--emb-uncond") p.embUncondFile = v;
            else if (a == "--emb-pool") p.embPoolFile = v;
            else p.embPoolUFile = v;
            i++;
        } else if (a == "--textcheck") {
            p.textcheck = true;
        } else if (a == "--ip-check") {
            o.ipCheck = true;
        } else if (a == "--clipdbg") {
            p.clipdbg = true;
        } else if (a == "--unetdbg") {
            p.unetdbg = true;
        } else if (a == "--dbgstage") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.dbgStage = val();
            i++;
        } else if (a == "--probe") {
            p.probe = true;
        } else if (a == "--probe-x") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.probeX = val();
            i++;
        } else if (a == "--probe-t") {
            if (!need(i, argc, a.c_str(), o)) break;
            p.probeT = std::strtof(val().c_str(), nullptr);
            i++;
        } else if (a == "-v" || a == "--verbose") {
            o.verbose++;
        } else if (isFlag(a)) {
            if (o.err.empty()) o.err = "unknown option " + a;
        } else {
            positional.push_back(a);
        }
        if (!o.err.empty()) break;
    }
    if (p.prompt.empty() && !positional.empty()) p.prompt = positional.front();
    if (p.height == 0) p.height = p.width;
    // Z-Image-Turbo is a distilled one-step-family model: CFG 1 avoids a second transformer pass
    // and 9 steps is the schedule its sigmas were tuned for. Explicit flags still win.
    p.stepsGiven = stepsGiven;
    p.cfgGiven = cfgGiven;
    if (p.arch == 4) {
        if (!stepsGiven) p.steps = 9;
        if (!cfgGiven) p.cfg = 1.0f;
    }
    if (p.arch == 5) {
        if (!stepsGiven) p.steps = 20;
        if (!cfgGiven) p.cfg = 3.0f;
    }
    // A fixed default seed made every default-parameter run reproduce the same noise field, and
    // some noise fields sit on a model out-of-distribution spot (over-exposed, magenta skin at
    // 768-class canvases). Draw a fresh seed unless the caller pinned one.
    if (!p.seedGiven) p.seed = std::random_device{}();
    if (p.useInit && p.initImage.empty()) o.err = "--init needs a path";
    if (!p.maskImage.empty() && p.initImage.empty()) o.err = "--mask needs --init";
    if (!p.ipAdapter.empty() && p.ipImage.empty() && p.ipEmb.empty()) o.err = "--ip-adapter needs --ip-image or --ip-emb";
    if (p.ipAdapter.empty() && !p.ipImage.empty()) o.err = "--ip-image needs --ip-adapter";
    if (p.ipScale < 0.0f || p.ipScale > 3.0f) o.err = "--ip-scale expects 0 .. 3";
    return o;
}

static std::string lowerCopy(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    return s;
}

static std::string metaLine(const std::string& text, const std::string& key) {
    const std::string pat = key + ": ";
    size_t p = text.find(pat);
    while (p != std::string::npos && p != 0 && text[p - 1] != '\n') p = text.find(pat, p + 1);
    if (p == std::string::npos) return {};
    size_t b = p + pat.size();
    size_t e = text.find('\n', b);
    return text.substr(b, e == std::string::npos ? std::string::npos : e - b);
}

static std::string metaBlock(const std::string& text, const std::string& key, const std::string& nextKey) {
    const std::string pat = key + ": ";
    size_t p = text.find(pat);
    while (p != std::string::npos && p != 0 && text[p - 1] != '\n') p = text.find(pat, p + 1);
    if (p == std::string::npos) return {};
    size_t b = p + pat.size();
    size_t e = std::string::npos;
    if (!nextKey.empty()) e = text.find("\n" + nextKey + ": ", b);
    std::string v = text.substr(b, e == std::string::npos ? std::string::npos : e - b);
    while (!v.empty() && (v.back() == '\n' || v.back() == '\r')) v.pop_back();
    return v;
}

static std::string findModelFile(const std::string& dir, const std::string& name) {
    std::error_code ec;
    const std::string want = lowerCopy(name);
    std::vector<std::string> hits;
    for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        if (!it->is_regular_file()) continue;
        std::string ext = lowerCopy(it->path().extension().string());
        if (ext != ".gguf" && ext != ".safetensors") continue;
        if (lowerCopy(it->path().filename().string()) == want || lowerCopy(it->path().stem().string()) == want)
            hits.push_back(it->path().string());
    }
    std::sort(hits.begin(), hits.end());
    for (const auto& h : hits)
        if (lowerCopy(fs::path(h).extension().string()) == ".gguf") return h;
    return hits.empty() ? std::string() : hits.front();
}

static std::string shellArg(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\' || c == '$' || c == '`') o += '\\';
        o += c;
    }
    o += '"';
    return o;
}

static std::string commandFromMeta(const std::string& meta, const std::string& modelDir, const std::string& unetOverride,
                                   std::string& err) {
    const std::string model = metaLine(meta, "model");
    const std::string size = metaLine(meta, "size");
    const std::string steps = metaLine(meta, "steps");
    const std::string samplerLine = metaLine(meta, "sampler");
    const std::string prompt = metaBlock(meta, "prompt", "negative");
    const std::string negative = metaBlock(meta, "negative", "");
    unsigned w = 0, h = 0;
    int nsteps = 0;
    float cfg = 0;
    unsigned seed = 0;
    if (model.empty() || prompt.empty() || std::sscanf(size.c_str(), "%ux%u", &w, &h) != 2 ||
        std::sscanf(steps.c_str(), "%d  cfg: %f  seed: %u", &nsteps, &cfg, &seed) != 3) {
        err = "not a generation image (need model, size, steps/cfg/seed and prompt)";
        return {};
    }
    std::string unet = unetOverride;
    if (unet.empty()) {
        if (modelDir.empty()) {
            err = "pass -m <model-dir> to resolve model '" + model + "'";
            return {};
        }
        unet = findModelFile(modelDir, model);
        if (unet.empty()) {
            err = "model '" + model + "' not found under " + modelDir;
            return {};
        }
    }
    std::error_code ec;
    if (!fs::is_regular_file(unet, ec)) {
        err = "UNet not found: " + unet;
        return {};
    }
    std::istringstream ss(samplerLine);
    std::string sampler, tok, spacing = "leading";
    bool vpred = false, zsnr = false;
    ss >> sampler;
    while (ss >> tok) {
        if (tok == "vpred") vpred = true;
        else if (tok == "zsnr") zsnr = true;
        else if (tok == "spacing:") ss >> spacing;
    }
    if (sampler.empty()) sampler = "euler";
    char cfgbuf[32];
    std::snprintf(cfgbuf, sizeof cfgbuf, "%.2f", cfg);
    std::string cmd = "InferVK";
    if (!modelDir.empty()) cmd += " -m " + shellArg(fs::path(modelDir).generic_string());
    cmd += " --unet " + shellArg(fs::path(unet).generic_string());
    cmd += " --prompt " + shellArg(prompt);
    if (!negative.empty()) cmd += " --neg " + shellArg(negative);
    cmd += " --width " + std::to_string(w) + " --height " + std::to_string(h);
    cmd += " --steps " + std::to_string(nsteps) + " --cfg " + std::string(cfgbuf) + " --seed " + std::to_string(seed);
    cmd += " --sampler " + sampler + " --spacing " + spacing;
    if (vpred) cmd += " --vpred";
    if (zsnr) cmd += " --zsnr";
    if (vpred && lowerCopy(model).find("vpred") == std::string::npos &&
        lowerCopy(model).find("v-pred") == std::string::npos)
        std::fprintf(stderr, "note: metadata says vpred but model '%s' has no vpred marker; "
                             "WAI/Illustrious are epsilon\n", model.c_str());
    return cmd;
}

static void usageTop() {
    std::printf(
        "InferVK %s - general-purpose inference on a self-built Vulkan compute engine\n"
        "\n"
        "usage:\n"
        "  infervk lm <args...>        language models: GGUF chat/inference, MoE, gemma3\n"
        "                              (run \"infervk lm --help\" for details)\n"
        "  infervk image <args...>     SDXL text-to-image\n"
        "  infervk audio <args...>     Stable Audio Open text-to-audio\n"
        "  infervk 3d <args...>        local SDF -> mesh stage (run \"infervk 3d --help\")\n"
        "  infervk server <args...>    OpenAI-compatible HTTP server (webui included)\n"
        "  infervk <args...>           legacy form: same as \"infervk image <args...>\"\n"
        "\n"
        "backends are separate executables next to infervk (infervk-lm.exe, ...); this\n"
        "entry forwards to them and reports their exit code.\n",
        INFERVK_VERSION_DIAL);
}

#ifdef _WIN32
#include <windows.h>
static int forwardExe(const std::string& exe, int argc, char** argv) {
    std::string target = exe;
    std::replace(target.begin(), target.end(), '/', '\\');
    std::string cmd = "\"" + target + "\"";
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (!a.empty() && a.find(' ') == std::string::npos && a.find('"') == std::string::npos &&
            a.find('\t') == std::string::npos) {
            cmd += " " + a;
        } else {
            cmd += " \"" + a + "\"";
            for (size_t p = cmd.find('"', cmd.size() - a.size() - 2); p != std::string::npos &&
                 p + 1 < cmd.size() && cmd[p + 1] != '\0' && cmd[p + 1] != ' ' &&
                 cmd[p + 1] != '\t';
                 p = cmd.find('"', p + 1))
                cmd.insert(p + 1, "\\");
        }
    }
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        std::fprintf(stderr, "error: cannot launch %s (win32 error %lu)\n", exe.c_str(),
                     (unsigned long)GetLastError());
        return 1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 1;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int)code;
}
#else
static int forwardExe(const std::string& exe, int argc, char** argv) {
    std::vector<char*> child;
    child.push_back(const_cast<char*>(exe.c_str()));
    for (int i = 2; i < argc; i++) child.push_back(argv[i]);
    child.push_back(nullptr);
    execv(exe.c_str(), child.data());
    std::fprintf(stderr, "error: cannot launch %s\n", exe.c_str());
    return 1;
}
#endif

static std::string selfDir() {
#ifdef _WIN32
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) return std::string();
    return std::filesystem::path(buf).parent_path().string();
#else
    return std::filesystem::path("/usr/local/bin").string();
#endif
}

static std::string humanBytes(uint64_t n) {
    static const char* units[] = {"B", "KB", "MB", "GB", "TB"};
    int u = 0;
    double v = (double)n;
    while (v >= 1024.0 && u + 1 < 5) {
        v /= 1024.0;
        u++;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f %s", v, units[u]);
    return buf;
}

static void printThreeDProbe(const ofc::threed::Probe& p, const std::string& dir) {
    std::printf("3d package:  %s\n", dir.c_str());
    std::printf("  family:    %s\n", p.familyName.c_str());
    std::printf("  role:      %s\n", p.role.c_str());
    if (!p.configPath.empty()) std::printf("  config:    %s\n", p.configPath.c_str());
    if (p.latentTokens > 0 || p.latentChannels > 0)
        std::printf("  latent:    %d x %d\n", p.latentTokens, p.latentChannels);
    if (p.depth > 0 || p.singleDepth > 0) {
        std::printf("  dit:       %d joint + %d single blocks, %d hidden, %d heads x %d, ctx %d\n",
                    p.depth, p.singleDepth, p.hidden, p.heads, p.headDim, p.contextDim);
    } else if (p.hidden > 0) {
        std::printf("  dit:       %d hidden, %d heads x %d, ctx %d\n", p.hidden, p.heads, p.headDim, p.contextDim);
    }
    if (p.resolution > 0) std::printf("  voxel:     %d^3, patch %d\n", p.resolution, p.patch);
    if (p.numExperts > 0)
        std::printf("  moe:       %d/%d layers, %d experts, top-%d\n",
                    p.numMoeLayers, p.depth, p.numExperts, p.moeTopK);
    std::printf("  weights:   %s in %zu files\n", humanBytes(p.weightBytes).c_str(), p.components.size());
    for (const auto& c : p.components)
        std::printf("    %-20s %10s  %s\n", c.role.c_str(), humanBytes(c.bytes).c_str(), c.path.c_str());
    std::printf("  status:    %s\n", ofc::threed::runnable(p) ? "runnable" : "probe only - no 3D sampler in the engine yet");
    for (const auto& n : p.notes) std::printf("  maps to:   %s\n", n.c_str());
    for (const auto& m : p.missing) std::printf("  missing:   %s\n", m.c_str());
    for (const auto& w : p.warn) std::printf("  warning:   %s\n", w.c_str());
}

// Krea2 text encoder harness: run Qwen3-VL-4B, keep the 12 hidden taps, dump them as f32.
// This is the entry point step B (the Krea2 DiT) consumes; it also makes the encoder testable on
// its own against tools/krea2_te_ref.py.
static int runKrea2Te(int argc, char** argv) {
    std::string te, prompt, out, idsFile, spv = "shaders";
    bool stream = false;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--qwen" || a == "--te") te = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--out" || a == "--taps") out = next();
        else if (a == "--ids") idsFile = next();
        else if (a == "--spv") spv = next();
        else if (a == "--stream") stream = true;
        else {
            std::printf("error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (te.empty()) {
        std::printf("error: krea2-te needs --qwen <qwen3vl-4b.gguf>\n");
        return 2;
    }
    if (prompt.empty() && idsFile.empty()) {
        std::printf("error: krea2-te needs --prompt \"...\" or --ids <file>\n");
        return 2;
    }
    std::string err;
    ofc::lm::LmModel model;
    ofc::lm::LmModel::Options lo;
    lo.ctx = 1024;
    lo.chunk = 128;
    lo.stageMb = 128;
    // The 4.08 GiB encoder needs its host copy *and* the driver's system-RAM mirror at once; with
    // under ~6 GB of free commit that fails as std::bad_alloc. Streaming keeps one tensor on the
    // host at a time and is slower, but it is the only way through when RAM is tight.
    lo.forceStream = stream;
    if (!model.load(te, spv, lo, err)) {
        std::printf("error: text encoder load failed: %s\n", err.c_str());
        return 1;
    }
    ofc::krea2::TextCond cond;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ofc::krea2::encode(model, prompt, cond, err)) {
        std::printf("error: encode failed: %s\n", err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("krea2-te: %d tokens x %d taps x %d dim, %.0f ms\n", cond.seq, ofc::krea2::kTapCount,
                cond.dim, ms);
    double rms = 0;
    for (float v : cond.hidden) rms += (double)v * v;
    rms = std::sqrt(rms / (double)cond.hidden.size());
    std::printf("  hidden rms %.5f, ids:", rms);
    for (int id : cond.ids) std::printf(" %d", id);
    std::printf("\n");
    if (!out.empty()) {
        if (FILE* f = std::fopen(out.c_str(), "wb")) {
            std::fwrite(cond.hidden.data(), 4, cond.hidden.size(), f);
            std::fclose(f);
            std::printf("  wrote %zu floats to %s\n", cond.hidden.size(), out.c_str());
        } else {
            std::printf("error: cannot write %s\n", out.c_str());
            return 1;
        }
    }
    return 0;
}

// Krea2 DiT harness: one forward pass from a latent + conditioning file, dumped as f32. This is the
// numeric entry point used to diff src/Modules/Diffusion/Krea2.cpp against tools/krea2_ref.py.
static std::vector<float> readF32File(const std::string& path, bool& ok) {
    ok = false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return {};
    std::vector<float> out;
    float buf[8192];
    size_t n;
    while ((n = std::fread(buf, 4, 8192, f)) > 0) out.insert(out.end(), buf, buf + n);
    ok = std::ferror(f) == 0;
    std::fclose(f);
    return out;
}

static int runKrea2Dit(int argc, char** argv) {
    std::string unet, condPath, latPath, outPath, spv = "shaders";
    int hw[2] = {0, 0};
    float timestep = 1.0f;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--unet" || a == "--dit") unet = next();
        else if (a == "--cond") condPath = next();
        else if (a == "--latent") latPath = next();
        else if (a == "--out") outPath = next();
        else if (a == "--spv") spv = next();
        else if (a == "--hw") {
            hw[0] = std::atoi(next().c_str());
            hw[1] = std::atoi(next().c_str());
        } else if (a == "--timestep") timestep = (float)std::atof(next().c_str());
        else {
            std::printf("error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (unet.empty() || condPath.empty() || latPath.empty() || !hw[0] || !hw[1]) {
        std::printf("error: krea2-dit needs --unet <pig.gguf> --cond <f.f32> --latent <f.f32> --hw H W\n");
        return 2;
    }
    bool okc = false, okl = false;
    std::vector<float> cond = readF32File(condPath, okc);
    std::vector<float> lat = readF32File(latPath, okl);
    if (!okc || cond.empty() || cond.size() % 30720) {
        std::printf("error: %s is not a (seq,12*2560) conditioning file\n", condPath.c_str());
        return 1;
    }
    if (!okl || lat.size() != (size_t)16 * hw[0] * hw[1]) {
        std::printf("error: %s is not a (16,%d,%d) latent\n", latPath.c_str(), hw[0], hw[1]);
        return 1;
    }
    const int seq = (int)(cond.size() / 30720);
    std::vector<float> out;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ofc::krea2::ditForward(unet, spv, cond, seq, lat, hw[0], hw[1], timestep, out, err)) {
        std::printf("error: %s\n", err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double rms = 0;
    for (float v : out) rms += (double)v * v;
    rms = std::sqrt(rms / (double)out.size());
    std::printf("krea2-dit: %d text + %d image tokens, %.0f ms, out rms %.4f\n", seq,
                (hw[0] / 2) * (hw[1] / 2), ms, rms);
    if (!outPath.empty()) {
        if (FILE* f = std::fopen(outPath.c_str(), "wb")) {
            std::fwrite(out.data(), 4, out.size(), f);
            std::fclose(f);
            std::printf("  wrote %zu floats to %s\n", out.size(), outPath.c_str());
        }
    }
    return 0;
}

// Krea2 text->latent harness: prompt -> Qwen3-VL taps -> 8-step flow euler -> latent file.
// With --taps the encoder is not loaded at all: the 4.08 GiB text encoder and the 4.2 GiB DiT
// cannot coexist on an 8 GB card, and keeping them in separate processes is the reliable split.
static int runKrea2Sample(int argc, char** argv) {
    std::string unet, te, prompt, out, taps, spv = "shaders";
    int hw[2] = {0, 0}, steps = 8;
    float shift = 1.15f;
    unsigned seed = 1234;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--unet" || a == "--dit") unet = next();
        else if (a == "--qwen" || a == "--te") te = next();
        else if (a == "--taps") taps = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--out") out = next();
        else if (a == "--spv") spv = next();
        else if (a == "--steps") steps = std::atoi(next().c_str());
        else if (a == "--shift") shift = (float)std::atof(next().c_str());
        else if (a == "--seed") seed = (unsigned)std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--hw") {
            hw[0] = std::atoi(next().c_str());
            hw[1] = std::atoi(next().c_str());
        } else {
            std::printf("error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (unet.empty() || !hw[0] || !hw[1]) {
        std::printf("error: krea2-sample needs --unet <pig.gguf> --hw H W\n");
        return 2;
    }
    if (taps.empty() && (te.empty() || prompt.empty())) {
        std::printf("error: krea2-sample needs --taps <f.f32> (from krea2-te --out) "
                    "or --qwen <te.gguf> --prompt \"...\"\n");
        return 2;
    }
    std::string err;
    std::vector<float> cond;
    if (!taps.empty()) {
        bool okc = false;
        cond = readF32File(taps, okc);
        if (!okc || cond.empty() || cond.size() % 30720) {
            std::printf("error: %s is not a (seq,12*2560) taps file\n", taps.c_str());
            return 1;
        }
        std::printf("taps: %zu tokens x 12 taps from %s\n", cond.size() / 30720, taps.c_str());
    } else {
        ofc::lm::LmModel model;
        ofc::lm::LmModel::Options lo;
        lo.ctx = 1024;
        lo.chunk = 128;
        lo.stageMb = 128;
        if (!model.load(te, spv, lo, err)) {
            std::printf("error: text encoder load failed: %s\n", err.c_str());
            return 1;
        }
        ofc::krea2::TextCond tc;
        if (!ofc::krea2::encode(model, prompt, tc, err)) {
            std::printf("error: encode failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("text: %d tokens x %d taps\n", tc.seq, ofc::krea2::kTapCount);
        cond = tc.hidden;
        // The 4.08 GiB encoder and the 3.92 GiB DiT cannot coexist on an 8 GB card.
        ofc::gpu::gShutdown();
    }
    std::vector<float> lat;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ofc::krea2::sample(unet, spv, cond, (int)(cond.size() / 30720), hw[0], hw[1], steps, shift, seed, lat, err)) {
        std::printf("error: sampling failed: %s\n", err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double rms = 0;
    for (float v : lat) rms += (double)v * v;
    rms = std::sqrt(rms / (double)lat.size());
    std::printf("krea2-sample: %dx%d latent, %d steps, shift %.2f, %.1f s, latent rms %.4f\n", hw[0], hw[1],
                steps, shift, ms / 1000.0, rms);
    if (!out.empty()) {
        if (FILE* f = std::fopen(out.c_str(), "wb")) {
            std::fwrite(lat.data(), 4, lat.size(), f);
            std::fclose(f);
            std::printf("  wrote %zu floats to %s\n", lat.size(), out.c_str());
        }
    }
    return 0;
}

// Shared layout/bbox options for the MOSS subcommands. Returns 1 when `a` was consumed, 0 when
// it is not a layout option, -1 on a malformed value (message already printed).
static int layoutOpt(const std::string& a, const std::function<std::string()>& next, GenParams& p, int& W, int& H) {
    if (a == "--box") {
        ofc::sdxl::MossBox b;
        if (!parseBoxCoords(next(), b)) {
            std::printf("error: --box expects x1,y1,x2,y2 (pixels, top-left origin)\n");
            return -1;
        }
        p.boxes.push_back(b);
        return 1;
    }
    if (a == "--box-label") {
        if (p.boxes.empty()) { std::printf("error: --box-label needs a preceding --box\n"); return -1; }
        p.boxes.back().label = next();
        p.boxes.back().labelSet = true;
        return 1;
    }
    if (a == "--box-caption") {
        if (p.boxes.empty()) { std::printf("error: --box-caption needs a preceding --box\n"); return -1; }
        p.boxes.back().caption = next();
        return 1;
    }
    if (a == "--box-text") {
        if (p.boxes.empty()) { std::printf("error: --box-text needs a preceding --box\n"); return -1; }
        p.boxes.back().text = next();
        p.boxes.back().hasText = true;
        if (!p.boxes.back().labelSet) p.boxes.back().label = "text";
        return 1;
    }
    if (a == "--layout-caption") { p.layoutCaption = next(); return 1; }
    if (a == "--layout-meta") {
        std::stringstream ss(next());
        std::string item;
        while (std::getline(ss, item, ','))
            if (!item.empty()) p.layoutMeta.push_back(item);
        return 1;
    }
    if (a == "--layout") { p.layoutJson = readLayoutArg(next()); return 1; }
    if (a == "--resume") { p.resumeFrom = next(); return 1; }
    if (a == "--checkpoint") { p.checkpointPath = next(); return 1; }
    if (a == "--task-id") { p.taskId = next(); return 1; }
    if (a == "--checkpoint-every") { p.checkpointEvery = std::atoi(next().c_str()); return 1; }
    if (a == "--stop-after") { p.stopAfter = std::atoi(next().c_str()); p.stopAfterGiven = true; return 1; }
    if (a == "--ip-adapter") { p.ipAdapter = next(); return 1; }
    if (a == "--ip-emb") { p.ipEmb = next(); return 1; }
    if (a == "--ip-scale") { p.ipScale = (float)std::atof(next().c_str()); return 1; }
    if (a == "--size") {
        const std::string v = next();
        int w = 0, h = 0;
        if (std::sscanf(v.c_str(), "%dx%d", &w, &h) == 2) {
            W = w; H = h;
        } else {
            W = H = std::atoi(v.c_str());
        }
        return 1;
    }
    if (a == "--width") { W = std::atoi(next().c_str()); return 1; }
    if (a == "--height") { H = std::atoi(next().c_str()); return 1; }
    return 0;
}

// MOSS text encoder: Qwen3.5-9B final normalised hidden state, written as (seq, 4096) f32.
static int runMossTe(int argc, char** argv) {
    std::string qwen, prompt, out, spv = "shaders";
    int ctx = 512, cw = 1024, ch = 1024;
    GenParams gp;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--qwen" || a == "--te") qwen = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--out") out = next();
        else if (a == "--spv") spv = next();
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else {
            const int lo = layoutOpt(a, next, gp, cw, ch);
            if (lo == 1) continue;
            if (lo < 0) return 2;
            std::printf("error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (qwen.empty()) {
        std::printf("error: moss-te needs --qwen <Qwen3.5-9B.gguf> --prompt \"...\" [--out cond.f32]\n");
        return 2;
    }
    gp.prompt = prompt;
    const std::string text = ofc::moss::promptFor(gp, cw, ch);
    if (text.empty()) {
        std::printf("error: moss-te needs --prompt or --box / --layout\n");
        return 2;
    }
    if (!gp.boxes.empty() || !gp.layoutJson.empty()) std::printf("layout: %s\n", text.c_str());
    std::string err;
    ofc::lm::LmModel model;
    ofc::lm::LmModel::Options lo;
    lo.ctx = ctx;
    lo.chunk = 16;
    lo.stageMb = 128;
    lo.forceStream = !std::getenv("MOSS_TE_RESIDENT");  // 5.7 GB Q4_K_M does not stay resident on 8 GB
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.load(qwen, spv, lo, err)) {
        std::printf("error: text encoder load failed: %s\n", err.c_str());
        return 1;
    }
    std::vector<float> cond;
    int seq = 0;
    if (!ofc::moss::encodeText(model, text, cond, seq, err)) {
        std::printf("error: encode failed: %s\n", err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("moss-te: %d tokens x 4096, %.0f ms\n", seq, ms);
    if (!out.empty()) {
        if (FILE* f = std::fopen(out.c_str(), "wb")) {
            std::fwrite(cond.data(), 4, cond.size(), f);
            std::fclose(f);
            std::printf("  wrote %zu floats to %s\n", cond.size(), out.c_str());
        } else {
            std::printf("error: cannot write %s\n", out.c_str());
            return 1;
        }
    }
    return 0;
}

// MOSS DiT numeric harness: latent + cond + timestep -> velocity f32 (diffed against
// tools/moss_dit_ref.py).
static int runMossDit(int argc, char** argv) {
    std::string dit, condPath, latPath, outPath, spv = "shaders";
    int hw[2] = {0, 0}, seq = 0, skip = -1;
    GenParams loraParams;
    float timestep = 500.0f;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--dit" || a == "--unet") dit = next();
        else if (a == "--cond") condPath = next();
        else if (a == "--latent") latPath = next();
        else if (a == "--out") outPath = next();
        else if (a == "--spv") spv = next();
        else if (a == "--seq") seq = std::atoi(next().c_str());
        else if (a == "--timestep" || a == "--t") timestep = (float)std::atof(next().c_str());
        else if (a == "--skip") skip = std::atoi(next().c_str());
        else if (a == "--lora") {
            GenParams::LoraSpec ls;
            ls.path = next();
            loraParams.loras.push_back(ls);
        }
        else if (a == "--lora-scale") {
            if (loraParams.loras.empty()) { std::printf("error: --lora-scale needs a preceding --lora\n"); return 2; }
            loraParams.loras.back().scale = std::strtof(next().c_str(), nullptr);
        }
        else if (a == "--hw") {
            hw[0] = std::atoi(next().c_str());
            hw[1] = std::atoi(next().c_str());
        } else {
            std::printf("error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (dit.empty() || condPath.empty() || latPath.empty() || !hw[0] || !hw[1]) {
        std::printf("error: moss-dit needs --dit <moss.gguf> --cond <f.f32> --latent <f.f32> --hw H W\n");
        return 2;
    }
    bool okc = false, okl = false;
    std::vector<float> cond = readF32File(condPath, okc);
    std::vector<float> lat = readF32File(latPath, okl);
    if (!okc || cond.empty() || cond.size() % 4096) {
        std::printf("error: %s is not a (seq,4096) conditioning file\n", condPath.c_str());
        return 1;
    }
    if (!seq) seq = (int)(cond.size() / 4096);
    if ((size_t)seq * 4096 != cond.size()) {
        std::printf("error: --seq %d disagrees with %zu conditioning floats\n", seq, cond.size());
        return 1;
    }
    if (!okl || lat.size() != (size_t)128 * hw[0] * hw[1]) {
        std::printf("error: %s is not a (128,%d,%d) latent\n", latPath.c_str(), hw[0], hw[1]);
        return 1;
    }
    std::vector<float> out;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    ofc::moss::setLora(loraParams.loras);
    if (!ofc::moss::ditForward(dit, spv, cond, seq, lat, hw[0], hw[1], timestep, out, err, skip)) {
        std::printf("error: %s\n", err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double rms = 0;
    for (float v : out) rms += (double)v * v;
    rms = std::sqrt(rms / (double)out.size());
    std::printf("moss-dit: %d text + %d image tokens, %.0f ms, out rms %.4f\n", seq, hw[0] * hw[1], ms, rms);
    if (!outPath.empty()) {
        if (FILE* f = std::fopen(outPath.c_str(), "wb")) {
            std::fwrite(out.data(), 4, out.size(), f);
            std::fclose(f);
            std::printf("  wrote %zu floats to %s\n", out.size(), outPath.c_str());
        }
    }
    return 0;
}

// MOSS latent -> PNG through the FLUX.2 VAE (BN un-normalise + 2x2 unshuffle + 32ch decoder).
static int runMossVae(int argc, char** argv) {
    std::string vae, latPath, out, rawOut, spv = "shaders";
    int hw[2] = {0, 0};
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--vae") vae = next();
        else if (a == "--latent") latPath = next();
        else if (a == "--out") out = next();
        else if (a == "--raw-out") rawOut = next();
        else if (a == "--spv") spv = next();
        else if (a == "--hw") {
            hw[0] = std::atoi(next().c_str());
            hw[1] = std::atoi(next().c_str());
        } else {
            std::printf("error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (vae.empty() || latPath.empty() || !hw[0] || !hw[1]) {
        std::printf("error: moss-vae needs --vae <flux2_vae.safetensors> --latent <f.f32> --hw H W [--out x.png]\n");
        return 2;
    }
    bool ok = false;
    std::vector<float> lat = readF32File(latPath, ok);
    if (!ok || lat.size() != (size_t)128 * hw[0] * hw[1]) {
        std::printf("error: %s is not a (128,%d,%d) latent\n", latPath.c_str(), hw[0], hw[1]);
        return 1;
    }
    std::string err;
    std::vector<float> rgb;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ofc::flux2vae::decode(vae, spv, lat, hw[0], hw[1], rgb, err)) {
        std::printf("error: FLUX.2 VAE decode failed: %s\n", err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const uint32_t W = (uint32_t)hw[1] * 16, H = (uint32_t)hw[0] * 16;
    double rms = 0;
    for (float v : rgb) rms += (double)v * v;
    rms = std::sqrt(rms / (double)rgb.size());
    std::printf("moss-vae: %ux%u in %.1f s, rgb rms %.4f\n", W, H, ms / 1000.0, rms);
    if (!rawOut.empty()) {
        if (FILE* f = std::fopen(rawOut.c_str(), "wb")) {
            std::fwrite(rgb.data(), 4, rgb.size(), f);
            std::fclose(f);
        }
    }
    if (!out.empty()) {
        if (!ofc::sdxl::writePngFile(out, rgb, W, H, 6, "moss")) {
            std::printf("error: cannot write %s\n", out.c_str());
            return 1;
        }
        std::printf("  wrote %s\n", out.c_str());
    }
    return 0;
}

// MOSS text->latent: prompt -> Qwen3.5 final hidden -> 42-block DiT Euler/CFG -> latent f32.
static int runMossSample(int argc, char** argv) {
    std::string dit, qwen, prompt, condPath, negPath, out, spv = "shaders";
    int hw[2] = {0, 0}, seq = 0, negSeq = 0, steps = 50, ctx = 512;
    float cfg = 3.0f;
    unsigned seed = 1234;
    GenParams gp;
    int dummyW = 0, dummyH = 0;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--dit" || a == "--unet") dit = next();
        else if (a == "--qwen" || a == "--te") qwen = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--cond") condPath = next();
        else if (a == "--neg") negPath = next();
        else if (a == "--seq") seq = std::atoi(next().c_str());
        else if (a == "--neg-seq") negSeq = std::atoi(next().c_str());
        else if (a == "--out") out = next();
        else if (a == "--spv") spv = next();
        else if (a == "--steps") steps = std::atoi(next().c_str());
        else if (a == "--cfg") cfg = (float)std::atof(next().c_str());
        else if (a == "--seed") seed = (unsigned)std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--hw") {
            hw[0] = std::atoi(next().c_str());
            hw[1] = std::atoi(next().c_str());
        } else {
            const int lo = layoutOpt(a, next, gp, dummyW, dummyH);
            if (lo == 1) continue;
            if (lo < 0) return 2;
            std::printf("error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (dit.empty() || !hw[0] || !hw[1]) {
        std::printf("error: moss-sample needs --dit <moss.gguf> --hw H W (latent grid, image/16)\n");
        return 2;
    }
    if (!condPath.empty() && (!gp.boxes.empty() || !gp.layoutJson.empty())) {
        std::printf("error: --box/--layout shape the prompt and need --qwen + --prompt (not a precomputed --cond)\n");
        return 2;
    }
    std::string err;
    std::vector<float> pos, neg, lat;
    bool resumed = false;
    int startStep = 0;
    std::string taskId = gp.taskId;
    ofc::moss::Checkpoint ck;
    if (!gp.resumeFrom.empty()) {
        if (!ofc::moss::loadCheckpoint(gp.resumeFrom, ck, err)) {
            std::printf("error: resume failed: %s\n", err.c_str());
            return 1;
        }
        resumed = true;
        if (!gp.stopAfterGiven) gp.stopAfter = 0;
        dit = ck.models.dit.empty() ? dit : ck.models.dit;
        spv = ck.spvDir.empty() ? spv : ck.spvDir;
        if (hw[0] == 0 || hw[1] == 0) {
            hw[0] = (int)(ck.params.height / 16);
            hw[1] = (int)(ck.params.width / 16);
        }
        if (steps == 50) steps = ck.params.steps;
        cfg = ck.params.cfg;
        seed = ck.params.seed;
        pos = ck.posCond; neg = ck.negCond;
        seq = ck.posSeq; negSeq = ck.negSeq;
        lat = ck.latent;
        startStep = std::max(0, std::min(ck.stepsDone, steps));
        taskId = ck.taskId.empty() ? taskId : ck.taskId;
        std::printf("resume: task %s at step %d/%d\n", taskId.c_str(), startStep, steps);
    }
    if (!resumed && !condPath.empty()) {
        bool ok = false;
        pos = readF32File(condPath, ok);
        if (!ok || pos.empty() || pos.size() % 4096) {
            std::printf("error: %s is not a (seq,4096) conditioning file\n", condPath.c_str());
            return 1;
        }
        if (!seq) seq = (int)(pos.size() / 4096);
    } else if (!resumed) {
        if (qwen.empty() || prompt.empty()) {
            std::printf("error: moss-sample needs --cond <f.f32> or --qwen <te.gguf> --prompt \"...\"\n");
            return 2;
        }
        ofc::lm::LmModel model;
        ofc::lm::LmModel::Options lo;
        lo.ctx = ctx;
        lo.chunk = 16;
        lo.stageMb = 128;
        lo.forceStream = !std::getenv("MOSS_TE_RESIDENT");
        if (!model.load(qwen, spv, lo, err)) {
            std::printf("error: text encoder load failed: %s\n", err.c_str());
            return 1;
        }
        gp.prompt = prompt;
        const std::string text = ofc::moss::promptFor(gp, hw[1] * 16, hw[0] * 16);
        if (text.empty()) {
            std::printf("error: moss-sample needs --prompt or --box / --layout\n");
            return 2;
        }
        if (!gp.boxes.empty() || !gp.layoutJson.empty()) std::printf("layout: %s\n", text.c_str());
        if (!ofc::moss::encodeText(model, text, pos, seq, err)) {
            std::printf("error: encode failed: %s\n", err.c_str());
            return 1;
        }
        if (cfg != 1.0f) {
            if (!ofc::moss::encodeText(model, "", neg, negSeq, err)) {
                std::printf("error: negative encode failed: %s\n", err.c_str());
                return 1;
            }
        }
        std::printf("text: %d positive tokens, %d negative tokens\n", seq, negSeq);
        ofc::gpu::gShutdown();
    }
    if (pos.empty()) {
        bool ok = false;
        pos = readF32File(condPath, ok);
        if (!ok || pos.empty() || pos.size() % 4096) {
            std::printf("error: %s is not a (seq,4096) conditioning file\n", condPath.c_str());
            return 1;
        }
    }
    if (!seq) seq = (int)(pos.size() / 4096);
    if (!negPath.empty()) {
        bool ok = false;
        neg = readF32File(negPath, ok);
        if (!ok || neg.empty() || neg.size() % 4096) {
            std::printf("error: %s is not a (seq,4096) negative conditioning file\n", negPath.c_str());
            return 1;
        }
        if (!negSeq) negSeq = (int)(neg.size() / 4096);
    }
    if (cfg != 1.0f && neg.empty()) {
        std::printf("error: CFG %.2f needs a negative conditioning (--neg <f.f32> from moss-te --prompt \"\")\n", cfg);
        return 2;
    }
    if (!resumed && !ofc::moss::applyImagePrompt(gp, pos, seq, neg, negSeq, err)) {
        std::printf("error: image prompt failed: %s\n", err.c_str());
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool paused = false;
    int stepsDone = startStep;
    std::string ckPath = gp.checkpointPath.empty() ? (out.empty() ? "moss-sample.ckpt.json" : out + ".ckpt.json") : gp.checkpointPath;
    auto onStep = [&](int done) {
        const bool periodic = gp.checkpointEvery > 0 && done % gp.checkpointEvery == 0;
        const bool target = gp.stopAfter > 0 && done >= gp.stopAfter && done < steps;
        if (!periodic && !target) return;
        std::string e;
        gp.prompt = prompt; gp.negative.clear();
        gp.width = (uint32_t)(hw[1] * 16); gp.height = (uint32_t)(hw[0] * 16);
        gp.steps = steps; gp.cfg = cfg; gp.seed = seed; gp.spvDir = spv;
        gp.models.dit = dit;
        if (!ofc::moss::saveCheckpoint(ckPath, taskId, gp, done, lat, pos, seq, neg, negSeq, e))
            std::printf("moss-sample: checkpoint failed: %s\n", e.c_str());
        else
            std::printf("moss-sample: checkpoint step %d/%d -> %s\n", done, steps, ckPath.c_str());
    };
    if (!ofc::moss::sample(dit, spv, pos, seq, neg, negSeq, hw[0], hw[1], steps, cfg, seed, lat, err,
                           startStep, gp.stopAfter, onStep, &paused, &stepsDone)) {
        std::printf("error: sampling failed: %s\n", err.c_str());
        return 1;
    }
    if (paused) {
        if (!out.empty()) {
            if (FILE* f = std::fopen(out.c_str(), "wb")) {
                std::fwrite(lat.data(), 4, lat.size(), f);
                std::fclose(f);
            }
        }
        std::printf("moss-sample: paused at step %d/%d; resume with --resume %s\n", stepsDone, steps, ckPath.c_str());
        return 0;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    double rms = 0;
    for (float v : lat) rms += (double)v * v;
    rms = std::sqrt(rms / (double)lat.size());
    std::printf("moss-sample: %dx%d latent, %d steps, cfg %.1f, %.1f s, latent rms %.4f\n", hw[0], hw[1], steps,
                cfg, ms / 1000.0, rms);
    if (!out.empty()) {
        if (FILE* f = std::fopen(out.c_str(), "wb")) {
            std::fwrite(lat.data(), 4, lat.size(), f);
            std::fclose(f);
            std::printf("  wrote %zu floats to %s\n", lat.size(), out.c_str());
        }
    }
    return 0;
}

// Krea2 text->PNG: sample a latent, then decode it with the Wan-family VAE. The two GPU phases run
// one after the other in the same process on purpose: sampling shuts its device down before the VAE
// brings its own up, so only one set of weights is ever resident.
static int runKrea2Image(int argc, char** argv) {
    std::string unet, vae, te, prompt, taps, out, latentOut, latentIn, spv = "shaders";
    int hw[2] = {0, 0}, size = 0, steps = 8;
    float shift = 1.15f, latScale = 0.3611f, latShift = 0.1159f;
    unsigned seed = 1234;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--unet" || a == "--dit") unet = next();
        else if (a == "--vae") vae = next();
        else if (a == "--qwen" || a == "--te") te = next();
        else if (a == "--taps") taps = next();
        else if (a == "--prompt") prompt = next();
        else if (a == "--out") out = next();
        else if (a == "--latent-out") latentOut = next();
        else if (a == "--latent") latentIn = next();
        else if (a == "--spv") spv = next();
        else if (a == "--steps") steps = std::atoi(next().c_str());
        else if (a == "--shift") shift = (float)std::atof(next().c_str());
        else if (a == "--seed") seed = (unsigned)std::strtoul(next().c_str(), nullptr, 10);
        else if (a == "--lat-scale") latScale = (float)std::atof(next().c_str());
        else if (a == "--lat-shift") latShift = (float)std::atof(next().c_str());
        else if (a == "--size") size = std::atoi(next().c_str());
        else if (a == "--hw") {
            hw[0] = std::atoi(next().c_str());
            hw[1] = std::atoi(next().c_str());
        } else {
            std::printf("error: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    if (size > 0 && (!hw[0] || !hw[1])) {
        if (size % 8) {
            std::printf("error: --size must be a multiple of 8 (the VAE decodes 8x)\n");
            return 2;
        }
        hw[0] = hw[1] = size / 8;
    }
    if (vae.empty() || !hw[0] || !hw[1] || (latentIn.empty() && unet.empty())) {
        std::printf("error: krea2-image needs --vae <qwen_image_vae.safetensors> --hw H W (or --size N) and\n"
                    "       either --unet <pig.gguf> with --taps/--qwen/--prompt, or --latent <f.f32>\n");
        return 2;
    }
    if (latentIn.empty() && taps.empty() && (te.empty() || prompt.empty())) {
        std::printf("error: krea2-image needs --taps <f.f32>, --latent <f.f32>, or --qwen <te.gguf> --prompt "
                    "\"...\"\n");
        return 2;
    }
    std::string err;
    std::vector<float> cond, lat;
    if (!latentIn.empty()) {
        bool okl = false;
        lat = readF32File(latentIn, okl);
        if (!okl || lat.size() != (size_t)16 * hw[0] * hw[1]) {
            std::printf("error: %s is not a (16,%d,%d) latent\n", latentIn.c_str(), hw[0], hw[1]);
            return 1;
        }
        std::printf("latent: %s, %dx%d (sampling skipped)\n", latentIn.c_str(), hw[0], hw[1]);
    } else if (!taps.empty()) {
        bool okc = false;
        cond = readF32File(taps, okc);
        if (!okc || cond.empty() || cond.size() % 30720) {
            std::printf("error: %s is not a (seq,12*2560) taps file\n", taps.c_str());
            return 1;
        }
        std::printf("taps: %zu tokens x 12 taps\n", cond.size() / 30720);
    } else {
        ofc::lm::LmModel model;
        ofc::lm::LmModel::Options lo;
        lo.ctx = 1024;
        lo.chunk = 128;
        lo.stageMb = 128;
        if (!model.load(te, spv, lo, err)) {
            std::printf("error: text encoder load failed: %s\n", err.c_str());
            return 1;
        }
        ofc::krea2::TextCond tc;
        if (!ofc::krea2::encode(model, prompt, tc, err)) {
            std::printf("error: encode failed: %s\n", err.c_str());
            return 1;
        }
        cond = tc.hidden;
        ofc::gpu::gShutdown();
    }

    if (lat.empty()) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!ofc::krea2::sample(unet, spv, cond, (int)(cond.size() / 30720), hw[0], hw[1], steps, shift, seed,
                                lat, err)) {
            std::printf("error: sampling failed: %s\n", err.c_str());
            return 1;
        }
        const double sampleMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("krea2: %d steps -> %dx%d latent in %.1f s\n", steps, hw[0], hw[1], sampleMs / 1000.0);
        if (!latentOut.empty()) {
            if (FILE* f = std::fopen(latentOut.c_str(), "wb")) {
                std::fwrite(lat.data(), 4, lat.size(), f);
                std::fclose(f);
                std::printf("  wrote latent %s\n", latentOut.c_str());
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    std::vector<float> rgb;
    if (!ofc::wanvae::decode(vae, spv, lat, hw[0], hw[1], latScale, latShift, rgb, err)) {
        std::printf("error: VAE decode failed: %s\n", err.c_str());
        return 1;
    }
    const double vaeMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    const uint32_t W = (uint32_t)hw[1] * 8, H = (uint32_t)hw[0] * 8;
    double rms = 0;
    for (float v : rgb) rms += (double)v * v;
    rms = std::sqrt(rms / (double)rgb.size());
    std::printf("krea2: VAE %ux%u in %.1f s, rgb rms %.4f\n", W, H, vaeMs / 1000.0, rms);
    if (!out.empty()) {
        char info[160];
        std::snprintf(info, sizeof info, "krea2, %d steps, seed %u, shift %.2f", steps, seed, shift);
        if (!ofc::sdxl::writePngFile(out, rgb, W, H, 6, info)) {
            std::printf("error: cannot write %s\n", out.c_str());
            return 1;
        }
        std::printf("  wrote %s\n", out.c_str());
    }
    return 0;
}


int main(int argc, char** argv) {
    ofc::enableUtf8Console();
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::signal(SIGINT, onSignal);
    std::signal(SIGTERM, onSignal);
#ifdef SIGBREAK
    std::signal(SIGBREAK, onSignal);
#endif
    if (argc >= 2) {
        const std::string sub = argv[1];
        if (sub == "--help" || sub == "-h" || sub == "--about") {
            usageTop();
            return 0;
        }
        if (sub == "--version" || sub == "-V") {
            std::printf("%s\n", INFERVK_VERSION);
            return 0;
        }
        if (sub == "krea2-te") return runKrea2Te(argc, argv);
        if (sub == "krea2-dit") return runKrea2Dit(argc, argv);
        if (sub == "krea2-sample") return runKrea2Sample(argc, argv);
        if (sub == "krea2-image") return runKrea2Image(argc, argv);
        if (sub == "moss-te") return runMossTe(argc, argv);
        if (sub == "moss-dit") return runMossDit(argc, argv);
        if (sub == "moss-sample") return runMossSample(argc, argv);
        if (sub == "moss-vae") return runMossVae(argc, argv);
        if (sub == "lm" || sub == "audio" || sub == "server" || sub == "3d") {
            const std::string dir = selfDir();
            const std::string exe =
                dir.empty() ? "" : dir + "/" + "infervk-" + sub + ".exe";
            std::string target = exe;
            if (target.empty() || !std::filesystem::exists(std::filesystem::path(target))) {
                target = "infervk-" + sub + ".exe";
            }
            return forwardExe(target, argc, argv);
        }
        if (sub == "image") {
            for (int i = 1; i + 1 < argc; i++) argv[i] = argv[i + 1];
            argc--;
            argv[argc] = nullptr;
        }
    }
    if (argc < 2) {
        usageTop();
        return 0;
    }
    Parsed o = parseArgs(argc, argv);
    if (o.help) {
        usageImage();
        return 0;
    }
    if (o.version) {
        std::printf("infervk image %s\nlicense: %s\n", INFERVK_VERSION_DIAL, kLicense);
        return 0;
    }
    if (!o.err.empty()) {
        std::printf("error: %s\n(run with --help)\n", o.err.c_str());
        return 1;
    }
    if (!o.metaIn.empty()) return printPngMeta(o.metaIn);
    if (!o.lineIn.empty()) {
        std::string meta, err;
        if (!readPngMetaText(o.lineIn, meta, err)) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        std::string cmd = commandFromMeta(meta, o.p.models.modelDir, o.p.models.unet, err);
        if (cmd.empty()) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        std::printf("%s\n", cmd.c_str());
        return 0;
    }
    GenParams& p = o.p;

    if (o.check) {
        std::printf("%s", deviceCheck(p.spvDir.empty() ? "shaders" : p.spvDir, o.bench).c_str());
        return 0;
    }

    if (o.ipCheck) {
        std::string err;
        if (!ipAdapterCheck(p, err)) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        return 0;
    }

    if (o.probe3d) {
        ofc::threed::Probe tp;
        std::string err;
        if (!ofc::threed::probeDir(o.probe3dDir, tp, err)) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        printThreeDProbe(tp, o.probe3dDir);
        return 0;
    }

    if (o.listModels) {
        std::string dir = o.listDir.empty() ? p.models.modelDir : o.listDir;
        if (dir.empty()) dir = ".";
        ofc::threed::Probe tp;
        std::string terr;
        if (ofc::threed::probeDir(dir, tp, terr)) {
            printThreeDProbe(tp, dir);
            return 0;
        }
        GenParams probe = p;
        probe.models.modelDir = dir;
        ModelSet set;
        std::string err;
        probe.prompt = "x";
        bool ok = resolveModels(probe, set, err);
        if (!ok) {
            std::printf("error: %s\n", err.c_str());
            return 1;
        }
        std::printf("model dir: %s\n", dir.c_str());
        if (probe.arch == 5) {
            std::printf("  arch:    moss (MOSS-Image DiT + Qwen3.5 text tower + FLUX.2 VAE)\n");
            std::printf("  dit:     %s\n", probe.models.dit.c_str());
            std::printf("  qwen:    %s\n", probe.models.qwen.c_str());
            std::printf("  vae:     %s\n", probe.models.vae.c_str());
        } else if (probe.arch == 4) {
            std::printf("  arch:    zimage (Z-Image-Turbo)\n");
            std::printf("  unet:    %s\n", probe.models.unet.c_str());
            std::printf("  qwen:    %s\n", probe.models.qwen.c_str());
            std::printf("  vae:     %s\n", probe.models.vae.c_str());
        } else if (probe.arch == 3) {
            std::printf("  arch:    flux (joint-attention DiT)\n");
            std::printf("  dit:     %s\n", probe.models.dit.c_str());
            std::printf("  t5:      %s\n", probe.models.t5.c_str());
            std::printf("  clip-l:  %s\n", probe.models.te1.c_str());
            std::printf("  vae:     %s\n", probe.models.vae.c_str());
            if (!probe.models.t5tok.empty()) std::printf("  t5-tok:  %s\n", probe.models.t5tok.c_str());
            if (!probe.models.clipTok.empty()) std::printf("  clip-tok:%s\n", probe.models.clipTok.c_str());
        } else {
            std::printf("  unet:    %s\n", probe.models.unet.c_str());
            std::printf("  clip-l:  %s\n", probe.models.te1.c_str());
            std::printf("  clip-g:  %s\n", probe.models.te2.c_str());
            std::printf("  vae:     %s\n", probe.models.vae.c_str());
        }
        if (!probe.models.tok1.empty()) std::printf("  tok1:    %s\n", probe.models.tok1.c_str());
        if (!probe.models.tok2.empty()) std::printf("  tok2:    %s\n", probe.models.tok2.c_str());
        if (!probe.models.taesd.empty()) std::printf("  taesd:   %s\n", probe.models.taesd.c_str());
        for (auto& w : set.warn) std::printf("  note: %s\n", w.c_str());
        return 0;
    }

    // --decode: VAE only, no prompt and no text encoders
    if (!o.decodeIn.empty()) {
        EvalModel m;
        ProgressFn onProgress = [&o](const Progress& pr) {
            if (pr.kind == Progress::Kind::Warning) {
                std::printf("warning: %s\n", pr.text.c_str());
            } else if (o.verbose > 0) {
                std::printf("[%.0f%%] %s\n", pr.progress * 100.0, pr.text.c_str());
            }
        };
        RunResult r = decodeLatentFile(m, p, o.decodeIn, onProgress);
        if (!r.ok) {
            std::printf("error: %s\n", r.error.c_str());
            return 1;
        }
        std::printf("decoded %s -> %s  %ux%u  %.0f ms\n", o.decodeIn.c_str(), r.outPath.c_str(), r.width, r.height,
                    r.totalMs);
        return 0;
    }

    if (p.prompt.empty() && p.promptsFile.empty() && p.resumeFrom.empty()) {
        std::printf("error: no prompt given\n(run with --help)\n");
        return 1;
    }
    if (p.width % 64 || p.height % 64 || p.width < 64 || p.height < 64) {
        std::printf("error: --width/--height must be multiples of 64 and at least 64 (e.g. 832x1216, 768x1024)\n");
        return 1;
    }

    EvalModel m;
    ProgressFn onProgress = [&o](const Progress& pr) {
        if (pr.kind == Progress::Kind::Warning) {
            std::printf("warning: %s\n", pr.text.c_str());
        } else if (o.verbose > 0) {
            std::printf("[%.0f%%] %s (%.0f ms)\n", pr.progress * 100.0, pr.text.c_str(), pr.ms);
        }
    };
    auto t0 = std::chrono::steady_clock::now();
    p.shouldCancel = [] { return gStop != 0; };
    // --prompts keeps the process (and therefore the 2.9 GB resident UNet) alive across prompts.
    // Two separate processes cannot share Vulkan device memory at all, so batching inside one
    // process is the only way to avoid reloading the weights for every image.
    std::vector<std::string> batch;
    if (!p.promptsFile.empty()) {
        std::ifstream f(p.promptsFile);
        if (!f) {
            std::printf("error: cannot read %s\n", p.promptsFile.c_str());
            return 1;
        }
        std::string line;
        while (std::getline(f, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
            size_t b = line.find_first_not_of(" \t");
            if (b == std::string::npos || line[b] == '#') continue;
            batch.push_back(line.substr(b));
        }
        if (batch.empty()) {
            std::printf("error: no prompts in %s\n", p.promptsFile.c_str());
            return 1;
        }
    } else {
        batch.push_back(p.prompt);
    }
    RunResult r;
    for (size_t bi = 0; bi < batch.size(); bi++) {
        GenParams q = p;
        q.prompt = batch[bi];
        if (!p.seedGiven) q.seed = std::random_device{}();
        if (batch.size() > 1) {
            std::string path = p.outPath;
            char suffix[16];
            std::snprintf(suffix, sizeof suffix, "_%03u", (unsigned)bi);
            size_t dot = path.find_last_of('.');
            if (dot == std::string::npos) path = path + suffix + ".png";
            else path = path.substr(0, dot) + suffix + path.substr(dot);
            q.outPath = path;
        }
        if (batch.size() > 1) {
            std::printf("\n[%zu/%zu] %.70s%s\n", bi + 1, batch.size(), batch[bi].c_str(),
                        batch[bi].size() > 70 ? "..." : "");
        }
        r = run(m, q, onProgress);
        if (!r.ok) break;
    }
    if (!r.ok) {
        std::printf("error: %s\n", r.error.c_str());
        return 1;
    }
    if (r.paused) {
        std::printf("\npaused  %s  %ux%u  seed %u  %d/%d steps\n", r.modelName.c_str(), r.width, r.height,
                    r.seed, r.stepsDone, r.steps);
        std::printf("  checkpoint: %s\n", r.checkpoint.c_str());
        std::printf("  resume with: --resume %s\n", r.checkpoint.c_str());
        return 0;
    }
    double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("\n%s  %s  %ux%u  seed %u  %d steps\n", r.ok ? "ok" : "failed", r.modelName.c_str(), r.width,
                r.height, r.seed, r.steps);
    if (!r.outPath.empty()) std::printf("  image: %s\n", r.outPath.c_str());
    std::printf("  total: %.2f s  (%.3f s/step)\n", total, r.secPerStep);
    return 0;
}
