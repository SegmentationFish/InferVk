// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once
// FLUX.2 VAE decoder (AutoencoderKLFlux2) for MOSS-Image: the 128-channel MOSS latent is
// BatchNorm-unnormalised, 2x2 pixel-unshuffled to 32 channels, post-quant-conv'd and decoded by
// the 96/192/384/384 decoder into 3-channel RGB in [-1, 1] (output is 16h x 16w).

#include <string>
#include <vector>

namespace ofc {
namespace flux2vae {

bool decode(const std::string& vaePath, const std::string& spvDir, const std::vector<float>& lat, int h,
            int w, std::vector<float>& rgb, std::string& err);

}  // namespace flux2vae
}  // namespace ofc
