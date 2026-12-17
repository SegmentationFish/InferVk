#!/usr/bin/env python
"""Torch reference for the FLUX.2 VAE decoder (AutoencoderKLFlux2) used by MOSS-Image.

  python tools/flux2_vae_ref.py <vae.safetensors> <latent.f32> <H> <W> <outdir>

Reads a (128,H,W) f32 latent, applies the pipeline's BatchNorm un-normalisation + 2x2 pixel
unshuffle + post_quant_conv + decoder, and writes stage dumps (same tags as the engine under
FLUX2VAE_DUMP) plus rgb.f32 (3,16H,16W).
"""
import json
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(12)


class ST:
    def __init__(self, path):
        self.f = open(path, 'rb')
        n = struct.unpack('<Q', self.f.read(8))[0]
        self.h = json.loads(self.f.read(n))
        self.base = 8 + n
        self.cache = {}

    def __getitem__(self, name):
        if name not in self.cache:
            e = self.h[name]
            dt = {'F32': np.float32, 'F16': np.float16}[e['dtype']]
            s, t = e['data_offsets']
            self.f.seek(self.base + s)
            a = np.frombuffer(self.f.read(t - s), dtype=dt).astype(np.float32)
            self.cache[name] = torch.from_numpy(a.reshape(e['shape']))
        return self.cache[name]


def main():
    vae, lat_path, H, W, outdir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    os.makedirs(outdir, exist_ok=True)
    st = ST(vae)
    dump = lambda n, t: np.asarray(t.detach().float().numpy(), dtype=np.float32).tofile(os.path.join(outdir, n + '.f32'))

    lat = torch.from_numpy(np.fromfile(lat_path, dtype=np.float32).reshape(128, H, W))
    mean, var = st['bn.running_mean'].view(128, 1, 1), st['bn.running_var'].view(128, 1, 1)
    z = lat * torch.sqrt(var + 1e-4) + mean
    z = z.reshape(32, 2, 2, H, W).permute(0, 3, 1, 4, 2).reshape(1, 32, 2 * H, 2 * W)
    dump('01_unshuf', z[0])
    z = F.conv2d(z, st['post_quant_conv.weight'], st['post_quant_conv.bias'])
    dump('02_postq', z[0])
    z = F.conv2d(z, st['decoder.conv_in.weight'], st['decoder.conv_in.bias'], padding=1)
    dump('03_convin', z[0])

    def gn(x, p):
        return F.group_norm(x, 32, st[p + '.weight'], st[p + '.bias'], eps=1e-6)

    def res(x, p, cin, cout):
        dbg = p == 'decoder.mid_block.resnets.0'
        hg = gn(x, p + '.norm1')
        if dbg: dump('dbg_gn0', hg[0])
        h = F.silu(hg)
        if dbg: dump('dbg_norm1', h[0])
        h = F.conv2d(h, st[p + '.conv1.weight'], st[p + '.conv1.bias'], padding=1)
        if dbg: dump('dbg_conv1', h[0])
        h = F.silu(gn(h, p + '.norm2'))
        if dbg: dump('dbg_norm2', h[0])
        h = F.conv2d(h, st[p + '.conv2.weight'], st[p + '.conv2.bias'], padding=1)
        if dbg: dump('dbg_conv2', h[0])
        if cin != cout:
            x = F.conv2d(x, st[p + '.conv_shortcut.weight'], st[p + '.conv_shortcut.bias'])
        return x + h

    def attn(x, p, C):
        B, _, hh, ww = x.shape
        r = x
        hq = gn(x, p + '.group_norm').flatten(2).transpose(1, 2)
        q = F.linear(hq, st[p + '.to_q.weight'], st[p + '.to_q.bias'])
        k = F.linear(hq, st[p + '.to_k.weight'], st[p + '.to_k.bias'])
        v = F.linear(hq, st[p + '.to_v.weight'], st[p + '.to_v.bias'])
        o = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        o = F.linear(o, st[p + '.to_out.0.weight'], st[p + '.to_out.0.bias'])
        o = o.transpose(1, 2).reshape(B, C, hh, ww)
        return r + o

    z = res(z, 'decoder.mid_block.resnets.0', 384, 384); dump('04_mid0', z[0])
    z = attn(z, 'decoder.mid_block.attentions.0', 384); dump('05_midattn', z[0])
    z = res(z, 'decoder.mid_block.resnets.1', 384, 384); dump('06_mid1', z[0])

    chans = [384, 384, 192, 96]
    for b in range(4):
        co = chans[b]
        for r in range(3):
            ci = chans[b - 1] if (r == 0 and b > 0) else co
            z = res(z, 'decoder.up_blocks.%d.resnets.%d' % (b, r), ci, co)
        if b < 3:
            p = 'decoder.up_blocks.%d.upsamplers.0' % b
            z = F.interpolate(z, scale_factor=2, mode='nearest')
            z = F.conv2d(z, st[p + '.conv.weight'], st[p + '.conv.bias'], padding=1)
        dump('1%d_upblock' % b, z[0])

    z = F.silu(gn(z, 'decoder.conv_norm_out')); dump('14_normout', z[0])
    z = F.conv2d(z, st['decoder.conv_out.weight'], st['decoder.conv_out.bias'], padding=1)
    dump('15_rgb', z[0])
    dump('rgb', z[0])
    print('vae ref: %dx%d rgb rms %.4f' % (z.shape[3], z.shape[2], float(z.pow(2).mean().sqrt())))


if __name__ == '__main__':
    main()
