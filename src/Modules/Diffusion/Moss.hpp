// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 InferX Open Inference Team
// InferVK - see LICENSE at the repository root. No warranty.
#pragma once
// MOSS-Image DiT (MOSSImageTransformer, 42 single-stream blocks, 4D RoPE, _situ FFN).
// Weights stay in their GGUF K-quant form; BF16/F32 tensors (time/modulation/embedders/head) are
// expanded to fp32 once at load. The text tower is Qwen3.5 (LmModel, tap == nLayer gives the
// final normalised hidden state).

#include "Modules/Diffusion/Eval.hpp"
#include "Modules/Diffusion/GenParams.hpp"
#include "Modules/Lm/LmModel.hpp"

#include <functional>
#include <string>
#include <vector>

namespace ofc {
namespace moss {

// One DiT forward: latent (128,h,w) + text conditioning (seq,4096) + timestep -> velocity (128,h,w).
// skipLayer >= 0 omits that block (CFG's unconditional branch skips block 22 by default).
bool ditForward(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& cond,
                int condSeq, const std::vector<float>& latent, int h, int w, float timestep,
                std::vector<float>& out, std::string& err, int skipLayer = -1);

// Text -> latent: MOSS flow-match Euler with the snapped training grid (shift 5.0), CFG over a
// positive and negative conditioning, and the unconditional branch skipping block 22.
// `startStep` resumes a saved Euler trajectory; `stopAfter` pauses when total completed steps
// reaches that number. `onStep(stepsDone)` is called after each step (used for checkpointing).
// `paused` / `stepsDone` report a graceful stop rather than a failure.
using SampleStepFn = std::function<void(int)>;
bool sample(const std::string& ditGguf, const std::string& spvDir, const std::vector<float>& posCond,
            int posSeq, const std::vector<float>& negCond, int negSeq, int h, int w, int steps,
            float guidance, unsigned seed, std::vector<float>& latent, std::string& err,
            int startStep = 0, int stopAfter = 0, const SampleStepFn& onStep = {},
            bool* paused = nullptr, int* stepsDone = nullptr);

// Checkpoint files: <json> plus sibling <prefix>.f32 (latent), .pos.f32 and .neg.f32.
bool saveCheckpoint(const std::string& jsonPath, const std::string& taskId, const sdxl::GenParams& p,
                    int stepsDone, const std::vector<float>& latent,
                    const std::vector<float>& posCond, int posSeq,
                    const std::vector<float>& negCond, int negSeq, std::string& err);
struct Checkpoint {
    std::string taskId, jsonPath, prompt, negative, layoutJson, spvDir;
    sdxl::ModelPaths models;
    sdxl::GenParams params;
    int stepsDone = 0, posSeq = 0, negSeq = 0;
    std::vector<float> latent, posCond, negCond;
};
bool loadCheckpoint(const std::string& jsonPath, Checkpoint& ck, std::string& err);

// Set the LoRA files/scales applied to every subsequent MOSS DiT Session (empty clears them).
void setLora(const std::vector<sdxl::GenParams::LoraSpec>& specs);

// IP-Adapter style image prompt: project a precomputed CLIP image embedding into N conditioning
// tokens and append them to the positive branch (zero tokens on the negative/CFG branch).
bool applyImagePrompt(const sdxl::GenParams& p, std::vector<float>& posCond, int& posSeq,
                      std::vector<float>& negCond, int& negSeq, std::string& err);

// Qwen3.5 chat template with enable_thinking=True and add_generation_prompt=True (single user turn).
std::string chatPrompt(const std::string& prompt);

// Tokenize + run Qwen3.5 + return last_hidden_state (seq, 4096).
bool encodeText(lm::LmModel& model, const std::string& prompt, std::vector<float>& cond, int& seq,
                std::string& err);

// MOSS layout prompt: pixel boxes (top-left origin on a canvasW x canvasH canvas) -> the compact
// JSON string with abs_centralized coordinates and yxyx order (official USERGUIDE schema).
std::string layoutPrompt(const std::vector<sdxl::MossBox>& boxes, const std::string& caption,
                         const std::vector<std::string>& meta, int canvasW, int canvasH);

// The prompt actually sent to Qwen3.5: layoutJson if set, else the layout built from boxes (with
// summary.caption = layoutCaption or the plain prompt), else the plain prompt.
std::string promptFor(const sdxl::GenParams& p, int canvasW, int canvasH);

// Full text -> PNG pipeline used by `infervk image --arch moss` (and --arch auto): streaming
// Qwen3.5 encode -> 42-block DiT sampling -> FLUX.2 VAE decode -> writeImageOut.
bool run(const sdxl::GenParams& in, const sdxl::ProgressFn& onProgress, sdxl::RunResult& res);

}  // namespace moss
}  // namespace ofc
