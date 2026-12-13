#!/usr/bin/env python
"""Reference for one qwen35 gated-delta-net block, with synthetic weights.

The point is to pin the *math and the memory layout* of src/Modules/Diffusion/../Lm gdnLayer +
shaders/gdn_recurrent.comp + conv1d_causal_silu.comp, not to match a checkpoint: random tensors
exercise the conv taps, the L2 norms, the decay/beta path and the recurrence just as well, and they
need no K-quant dequantiser.

  python tools/gdn_ref.py --out output/gdn
  # writes <out>/w_*.f32 (weights), <out>/x.f32 (input), <out>/y_ref.f32 (expected output)

Dimensions come from the real GGUF: d_model 4096, d_state 128, k-heads 16, v-heads 32, conv 4.
"""

import argparse
import os

import numpy as np

D = 4096      # d_model
SV = 128      # head (key == value) dim
HK = 16       # key heads
HV = 32       # value heads
KERN = 4      # conv1d taps
KEY = SV * HK          # 2048
VAL = SV * HV          # 4096
QKV = 2 * KEY + VAL    # 8192


def silu(x):
    return x / (1.0 + np.exp(-x))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def l2norm(x, eps=1e-6):
    # ggml_l2_norm: x / max(||x||, eps) over the last axis
    n = np.sqrt((x * x).sum(-1, keepdims=True))
    return x / np.maximum(n, eps)


def conv1d_causal(x):
    """x: [T, QKV], weight [KERN, QKV], zero history -> silu output."""
    T, C = x.shape
    pad = np.zeros((KERN - 1, C), dtype=x.dtype)
    xi = np.concatenate([pad, x], 0)
    out = np.zeros((T, C), dtype=x.dtype)
    for kx in range(KERN):
        out += xi[kx:kx + T] * W["conv"][kx]
    return silu(out)


def gdn_layer(x):
    """x: [T, D] -> [T, D]"""
    T = x.shape[0]
    qkv = x @ W["wqkv"].T                       # [T, QKV] = q|k|v
    z = x @ W["wgate"].T                        # [T, VAL]
    conv = conv1d_causal(qkv)                    # [T, QKV]

    q = conv[:, :KEY].reshape(T, HK, SV)
    k = conv[:, KEY:2 * KEY].reshape(T, HK, SV)
    v = conv[:, 2 * KEY:].reshape(T, HV, SV)
    q = l2norm(q)
    k = l2norm(k)
    rep = HV // HK
    q = np.repeat(q, rep, axis=1)                # [T, HV, SV]
    k = np.repeat(k, rep, axis=1)

    beta = 1.0 / (1.0 + np.exp(-(x @ W["wbeta"].T)))            # [T, HV]
    alpha = x @ W["walpha"].T                                   # [T, HV]
    gate = W["a"] * softplus(alpha + W["dt"])                    # [T, HV], <= 0

    state = np.zeros((HV, SV, SV), dtype=np.float64)             # [head][j][i]
    out = np.zeros((T, HV, SV), dtype=np.float64)
    scale = 1.0 / np.sqrt(SV)
    for t in range(T):
        decay = np.exp(gate[t])                                  # [HV]
        for h in range(HV):
            row = state[h]                                       # [SV j, SV i]
            pred = (row * decay[h]) @ k[t, h]                    # [SV j]
            delta = (v[t, h] - pred) * beta[t, h]                # [SV j]
            state[h] = row * decay[h] + np.outer(delta, k[t, h])
            out[t, h] = (state[h] @ q[t, h]) * scale

    y = out.reshape(T, VAL)
    y = y * silu(z)                                              # gated RMSNorm over head dim
    n = np.sqrt((y.reshape(T, HV, SV) ** 2).mean(-1, keepdims=True))
    y = (y.reshape(T, HV, SV) / (n + 1e-6)).reshape(T, VAL) * W["norm"]
    return y @ W["wout"].T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/gdn")
    ap.add_argument("--tokens", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(1234)
    def r(shape, s=0.02):
        return (rng.standard_normal(shape) * s).astype(np.float32)

    W = {
        "wqkv": r((QKV, D)),
        "wgate": r((VAL, D)),
        "wbeta": r((HV, D)),
        "walpha": r((HV, D)),
        "conv": r((KERN, QKV), 0.5),
        "a": (-np.abs(rng.standard_normal(HV)) * 0.5).astype(np.float32),  # = -exp(A_log) <= 0
        "dt": r((HV,), 0.1),
        "norm": (1.0 + r((VAL,), 0.05)).astype(np.float32),
        "wout": r((D, VAL)),
    }
    x = (rng.standard_normal((args.tokens, D)) * 1.0).astype(np.float32)
    y = gdn_layer(x.astype(np.float64))

    for name, arr in W.items():
        np.asarray(arr, dtype=np.float32).tofile(os.path.join(args.out, "w_%s.f32" % name))
    x.tofile(os.path.join(args.out, "x.f32"))
    np.asarray(y, dtype=np.float32).tofile(os.path.join(args.out, "y_ref.f32"))
    print("tokens %d, y rms %.4f -> %s" % (args.tokens, float(np.sqrt((y ** 2).mean())), args.out))
