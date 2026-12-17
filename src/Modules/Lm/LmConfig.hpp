// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once

#include "Modules/Model/Gguf.hpp"

#include <string>

namespace ofc {
namespace lm {

struct LmConfig {
    std::string arch;
    int nLayer = 0, dim = 0, ffn = 0, nHead = 0, nKvHead = 0, hd = 0, vocab = 0, ctxTrain = 0;
    float eps = 1e-6f, theta = 10000.0f;
    int ropeDim = 0;
    bool qkNorm = false;
    int nExpert = 0, nExpertUsed = 0, ffnExp = 0, nShared = 0, ffnShared = 0;
    bool normTopk = true;

    bool gemma = false;
    bool gelu = false;
    bool sandwich = false;
    float embedScale = 1.0f;
    float logitSoftcap = 0.0f;
    int slidingWindow = 0;
    int globalEvery = 0;
    float thetaLocal = 0.0f;
    float ropeScale = 1.0f;

    bool moe() const { return nExpert > 0; }
    int kvDim() const { return nKvHead * hd; }
    bool globalLayer(int l) const { return globalEvery > 0 ? ((l + 1) % globalEvery == 0) : true; }

    // ---- Gated DeltaNet (Qwen3.5 / qwen3next): most layers are linear-attention, every
    // `fullAttnInterval`-th one is a normal attention layer.
    int ssmInner = 0;  // d_inner == value_dim
    int ssmState = 0;  // head_v_dim == head_k_dim == d_state
    int ssmGroups = 0; // n_k_heads
    int ssmRank = 0;   // n_v_heads (also the decay/dt rank)
    int ssmConv = 0;   // causal conv1d kernel width
    int fullAttnInterval = 0;
    bool qGate = false;  // full-attention layers fuse q with a sigmoid output gate: attn_q is 2*nHead*hd wide
    // Value/key head counts of the linear layers follow the same split llama.cpp uses:
    //   key_dim = groups*state, value_dim = rank*state, conv width = 2*key_dim + value_dim.
    bool hybrid() const { return ssmInner > 0; }
    int ssmKeyDim() const { return ssmGroups * ssmState; }
    int ssmValueDim() const { return ssmRank * ssmState; }
    int ssmConvDim() const { return 2 * ssmKeyDim() + ssmValueDim(); }
    // Full attention on layers where (l+1) divides by the interval, linear attention elsewhere.
    bool linearLayer(int l) const {
        return hybrid() && fullAttnInterval > 0 && ((l + 1) % fullAttnInterval != 0);
    }
};

bool lmConfigFromGguf(const GgufFile& g, LmConfig& c, std::string& err);

}  // namespace lm
}  // namespace ofc
