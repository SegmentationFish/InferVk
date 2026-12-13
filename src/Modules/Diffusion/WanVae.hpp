// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once
// Wan-family 3D causal VAE decoder (the `qwen_image_vae.safetensors` shipped with Krea2), reduced to
// a single frame. Every temporal kernel in this VAE is causal, so output frame 0 only ever reads
// input frame 0: the 3x3x3 convolutions collapse to their last temporal tap and `upsample3d` keeps
// only the first half of its time_conv output. No 3D convolution is needed.

#include <string>
#include <vector>

namespace ofc {
namespace wanvae {

// Decodes a (16, h, w) latent into CHW RGB in [-1, 1]. The output image is 8h x 8w.
// `scale`/`shift` undo the latent normalisation (Wan21/Qwen-Image use 0.3611 / 0.1159).
bool decode(const std::string& vaePath, const std::string& spvDir, const std::vector<float>& lat, int h,
            int w, float scale, float shift, std::vector<float>& rgb, std::string& err);

}  // namespace wanvae
}  // namespace ofc
