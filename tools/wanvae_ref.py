#!/usr/bin/env python
"""Torch reference for the Wan-family VAE decoder (qwen_image_vae.safetensors), single frame.

The C++ side (src/Modules/Diffusion/WanVae.cpp) collapses the causal 3D convolutions to their last
temporal tap and keeps frame 0 only. This script runs the *unmodified* 3D graph with T=1 latents and
writes frame 0 of every stage, so the collapse itself is what gets verified.

  python tools/wanvae_ref.py <vae.safetensors> <latent.f32> <h> <w> <outdir>
"""

import json
import math
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

DT = torch.float32


def load_safetensors(path):
    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            shp = info["shape"]
            dt = info["dtype"]
            b0, b1 = info["data_offsets"]
            f.seek(base + b0)
            raw = f.read(b1 - b0)
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                f32 = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
            elif dt == "F32":
                f32 = np.frombuffer(raw, dtype=np.float32)
            else:
                raise SystemExit("unsupported dtype %s for %s" % (dt, name))
            out[name] = torch.from_numpy(f32.reshape(shp).copy()).to(DT)
    return out


def rms_norm(x, gamma, scale):
    # F.normalize(x, dim=1) * sqrt(C) * gamma, i.e. per-pixel unit RMS over the channel axis
    return F.normalize(x, dim=1) * scale * gamma


def causal_conv3d(x, w, b):
    # CausalConv3d pads (k-1) frames in front of time and k//2 on each spatial side, per axis:
    # the 1x1x1 projections pad nothing, time_conv only pads time.
    kt, kh, kw = w.shape[2], w.shape[3], w.shape[4]
    x = F.pad(x, (kw // 2, kw // 2, kh // 2, kh // 2, 2 * ((kt - 1) // 2), 0))
    return F.conv3d(x, w, b)


class Ref:
    def __init__(self, w):
        self.w = w
        self.stages = []

    def g(self, n):
        return self.w[n]

    def conv1x1_3d(self, x, p):
        return causal_conv3d(x, self.g(p + ".weight"), self.g(p + ".bias"))

    def resblock(self, x, p, cin, cout):
        h = rms_norm(x, self.g(p + ".residual.0.gamma"), math.sqrt(cin))
        h = F.silu(h)
        h = causal_conv3d(h, self.g(p + ".residual.2.weight"), self.g(p + ".residual.2.bias"))
        h = rms_norm(h, self.g(p + ".residual.3.gamma"), math.sqrt(cout))
        h = F.silu(h)
        h = causal_conv3d(h, self.g(p + ".residual.6.weight"), self.g(p + ".residual.6.bias"))
        sc = x
        if cin != cout:
            sc = causal_conv3d(x, self.g(p + ".shortcut.weight"), self.g(p + ".shortcut.bias"))
        return x + h if cin == cout else sc + h

    def attn(self, x, p, C):
        ident = x
        b, c, t, hh, ww = x.shape
        xt = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, hh, ww)
        n = rms_norm(xt, self.g(p + ".norm.gamma"), math.sqrt(c))
        qkv = F.conv2d(n, self.g(p + ".to_qkv.weight"), self.g(p + ".to_qkv.bias"))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b * t, c, -1).transpose(1, 2)
        k = k.reshape(b * t, c, -1).transpose(1, 2)
        v = v.reshape(b * t, c, -1).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v)
        o = o.transpose(1, 2).reshape(b * t, c, hh, ww)
        o = F.conv2d(o, self.g(p + ".proj.weight"), self.g(p + ".proj.bias"))
        o = o.reshape(b, t, c, hh, ww).permute(0, 2, 1, 3, 4)
        return ident + o

    def upsample(self, x, p, mode):
        b, c, t, hh, ww = x.shape
        if mode == "up3d":
            x = causal_conv3d(x, self.g(p + ".time_conv.weight"), self.g(p + ".time_conv.bias"))
            x = x.reshape(b, 2, c, t, hh, ww)
            x = torch.stack((x[:, 0], x[:, 1]), 3)
            x = x.reshape(b, c, t * 2, hh, ww)
            t = x.shape[2]
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, hh, ww)
        x = F.interpolate(x, scale_factor=2.0, mode="nearest-exact")
        x = F.conv2d(x, self.g(p + ".resample.1.weight"), self.g(p + ".resample.1.bias"), padding=1)
        c2, h2, w2 = x.shape[1], x.shape[2], x.shape[3]
        return x.reshape(b, t, c2, h2, w2).permute(0, 2, 1, 3, 4)


def main():
    if len(sys.argv) < 6:
        raise SystemExit(__doc__)
    vae_path, lat_path, h, w, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    os.makedirs(outdir, exist_ok=True)
    W = load_safetensors(vae_path)
    r = Ref(W)

    lat = np.fromfile(lat_path, dtype=np.float32).reshape(16, h, w)
    x = torch.from_numpy(lat.copy()).to(DT)[None, :, None]  # (1,16,1,h,w)
    scale, shift = 0.3611, 0.1159
    x = x / scale + shift

    def dump(tag, t):
        # frame 0 only, CHW
        np.asarray(t[0, :, 0].detach().numpy(), dtype=np.float32).tofile(os.path.join(outdir, tag + ".f32"))

    dump("00_latent", x)
    x = causal_conv3d(x, r.g("conv2.weight"), r.g("conv2.bias"))
    x = causal_conv3d(x, r.g("decoder.conv1.weight"), r.g("decoder.conv1.bias"))
    dump("01_conv1", x)
    C = x.shape[1]
    x = r.resblock(x, "decoder.middle.0", C, C)
    dump("02_mid_res0", x)
    x = r.attn(x, "decoder.middle.1", C)
    dump("03_mid_attn", x)
    x = r.resblock(x, "decoder.middle.2", C, C)
    dump("04_mid_res1", x)

    # Walk the flat `upsamples` list exactly as the checkpoint stores it.
    idx = 0
    stage_tags = {3: "11_up3", 7: "13_up7", 11: "14_up11"}
    while True:
        p = "decoder.upsamples.%d" % idx
        if not any(k.startswith(p + ".") for k in W):
            break
        if r.w.get(p + ".residual.0.gamma") is not None:
            cin = int(r.g(p + ".residual.0.gamma").shape[0])
            cout = int(r.g(p + ".residual.2.weight").shape[0])
            x = r.resblock(x, p, cin, cout)
            tag = {0: "10_up0", 1: "10_up1", 2: "10_up2", 4: "12_up4"}.get(idx)
            if tag:
                dump(tag, x)
        else:
            mode = "up3d" if (p + ".time_conv.weight") in W else "up2d"
            x = r.upsample(x, p, mode)
            if idx in stage_tags:
                dump(stage_tags[idx], x)
        idx += 1
        if idx > 40:
            raise SystemExit("upsamples list did not terminate")

    x = rms_norm(x, r.g("decoder.head.0.gamma"), math.sqrt(96))
    x = F.silu(x)
    x = causal_conv3d(x, r.g("decoder.head.2.weight"), r.g("decoder.head.2.bias"))
    dump("16_rgb", x)
    print("frames %d, image %dx%d" % (x.shape[2], x.shape[4] * 8, x.shape[3] * 8))


if __name__ == "__main__":
    main()
