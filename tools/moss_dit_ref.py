#!/usr/bin/env python
"""Torch reference for MOSS-Image's DiT (MOSSImageTransformer), mirroring pipeline_moss_image.py.

Weights are streamed layer by layer out of the quantised GGUF with `gguf.dequantize`, so a 5B
model never has to sit in RAM at once. Everything runs in fp32 (the engine dequantises K-quants
and BF16 to fp32 inside its GEMMs), which keeps the diff to the engine at rounding level.

  python tools/moss_dit_ref.py <moss.gguf> <outdir> [--latent-hw H W] [--seq S] [--t 500]
                              [--layers N] [--seed 7]

Writes the inputs (cond.f32, latent.f32) and stage dumps into <outdir>.
"""
import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
import gguf

torch.set_num_threads(12)

DIM, FFN, HEADS, HD, TXTD, LAT, NL, FREQ = 3072, 8192, 24, 128, 4096, 128, 42, 256
EPS = 1e-6


def rms(x, w):
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    return y * w


def situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def rope_table(height, width, text_len):
    """[T, 128]: first 64 = sin(4 coords * 16 bands), next 64 = cos."""
    bands = 1.0 / (10000.0 ** (torch.arange(16, dtype=torch.float32) / 16))
    rows = []
    for h in range(height):
        for w in range(width):
            rows.append((0.0, float(text_len), h - (height - 1) / 2.0, w - (width - 1) / 2.0))
    for t in range(text_len):
        rows.append((0.0, float(t), 0.0, 0.0))
    c = torch.tensor(rows, dtype=torch.float32)              # [T, 4]
    phase = c.unsqueeze(-1) * bands                          # [T, 4, 16]
    return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2)   # [T, 128]


def rotate(x, rope):
    """x: [T, heads, 128], rope: [T, 128]."""
    sin = rope[:, :64].unsqueeze(1)
    cos = rope[:, 64:].unsqueeze(1)
    a, b = x.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)


def attention(q, k, v, rope):
    """q,k,v: [T, 3072] -> [T, 3072]; full dense attention, 24 heads, hd 128."""
    T = q.shape[0]
    q = rotate(q.reshape(T, HEADS, HD), rope).transpose(0, 1)
    k = rotate(k.reshape(T, HEADS, HD), rope).transpose(0, 1)
    v = v.reshape(T, HEADS, HD).transpose(0, 1)
    o = F.scaled_dot_product_attention(q, k, v)
    return o.transpose(0, 1).reshape(T, HEADS * HD)


class Reader:
    def __init__(self, path):
        self.r = gguf.GGUFReader(path)
        self.by = {t.name: t for t in self.r.tensors}
        self.cache = {}

    def __call__(self, name):
        if name not in self.cache:
            t = self.by[name]
            self.cache[name] = torch.from_numpy(np.asarray(gguf.dequantize(t.data, t.tensor_type), dtype=np.float32))
        return self.cache[name]

    def drop_layer(self, l):
        p = 'layers.%d.' % l
        for k in [k for k in self.cache if k.startswith(p)]:
            del self.cache[k]

    def lin(self, x, prefix, bias=False):
        w = self(prefix + '.weight')
        y = x @ w.T
        if bias:
            y = y + self(prefix + '.bias')
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gguf')
    ap.add_argument('outdir')
    ap.add_argument('--latent-hw', nargs=2, type=int, default=[4, 4])
    ap.add_argument('--seq', type=int, default=5)
    ap.add_argument('--t', type=float, default=500.0)
    ap.add_argument('--layers', type=int, default=NL)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    H, W = a.latent_hw
    S = a.seq
    img = H * W
    T = img + S

    rng = np.random.default_rng(a.seed)
    latent = rng.standard_normal((LAT, H, W)).astype(np.float32) * 0.5
    cond = rng.standard_normal((S, TXTD)).astype(np.float32) * 0.5
    latent.tofile(os.path.join(a.outdir, 'latent.f32'))
    cond.tofile(os.path.join(a.outdir, 'cond.f32'))

    R = Reader(a.gguf)
    dump = lambda name, t: np.asarray(t.detach().float().numpy(), dtype=np.float32).tofile(
        os.path.join(a.outdir, name + '.f32'))

    # ---- time tower
    half = FREQ // 2
    freq = 10000.0 ** (-torch.arange(half, dtype=torch.float64) / half)
    phase = torch.tensor([a.t], dtype=torch.float64)[:, None] * freq
    emb = torch.cat((phase.cos(), phase.sin()), -1).float()          # [1, 256]
    time = R.lin(emb, 'time_embedding.0', True)
    time = torch.nn.functional.silu(time)
    time = R.lin(time, 'time_embedding.2', True)                     # [1, 3072]
    mod = R.lin(time, 'shared_block_modulation', True).view(6, DIM)
    head = R.lin(time, 'video_head_modulation', True).view(2, DIM)
    dump('time', time)
    dump('mod', mod)
    dump('head', head)

    # ---- rope
    rope = rope_table(H, W, S)
    dump('rope', rope)
    rope_text = rope[img:]

    # ---- video embedder
    v = torch.from_numpy(latent.reshape(LAT, img).T.copy())          # [img, 128]
    video = R.lin(v, 'video_embedder', True)                         # [img, 3072]
    dump('video', video)

    # ---- text embedder
    x = R.lin(torch.from_numpy(cond), 'text_embedder.proj', True)
    for b in range(2):
        p = 'text_embedder.blocks.%d' % b
        qkv = R.lin(rms(x, R(p + '.norm1.weight')), p + '.qkv', True)
        q, k, vv = qkv.chunk(3, -1)
        q = rms(q.reshape(S, HEADS, HD), R(p + '.q_norm.weight')).reshape(S, DIM)
        k = rms(k.reshape(S, HEADS, HD), R(p + '.k_norm.weight')).reshape(S, DIM)
        attn = attention(q, k, vv, rope_text)
        x = x + R.lin(attn, p + '.proj', True)
        y = rms(x, R(p + '.norm2.weight'))
        h = situ(R.lin(y, p + '.ffn_up', True), R.lin(y, p + '.ffn_gate', True))
        x = x + R.lin(h, p + '.ffn_down', True)
    text = x
    dump('text', text)

    x = torch.cat((video, text), 0)                                  # [T, 3072]
    dump('combined', x)

    # ---- 42 blocks
    for l in range(min(a.layers, NL)):
        p = 'layers.%d' % l
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod.unbind(0)
        y = rms(x, R(p + '.norm1.weight')) * (1 + scale_a) + shift_a
        q = R.lin(y, p + '.proj.q')
        k = R.lin(y, p + '.proj.k')
        vv = R.lin(y, p + '.proj.v')
        q = rms(q.reshape(T, HEADS, HD), R(p + '.q_norm.weight')).reshape(T, DIM)
        k = rms(k.reshape(T, HEADS, HD), R(p + '.k_norm.weight')).reshape(T, DIM)
        attn = attention(q, k, vv, rope)
        x = x + R.lin(attn, p + '.proj.o') * gate_a
        y = rms(x, R(p + '.norm2.weight')) * (1 + scale_f) + shift_f
        upg = R.lin(y, p + '.proj.ffn_up_gate')
        hidden, gate = upg.chunk(2, -1)
        x = x + R.lin(situ(hidden, gate), p + '.proj.ffn_down') * gate_f
        R.drop_layer(l)
        dump('block%02d' % l, x)

    # ---- final (video tokens only)
    xv = rms(x[:img], R('final_norm_video.weight'))
    xv = xv * (1 + head[1]) + head[0]
    out = R.lin(xv, 'final_linear_video')
    dump('final', xv)
    dump('out', out)
    print('moss ref: T=%d (img %d + text %d), layers %d, out rms %.4f' % (
        T, img, S, min(a.layers, NL), float(out.pow(2).mean().sqrt())))


if __name__ == '__main__':
    main()
