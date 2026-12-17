#!/usr/bin/env python
"""Layer-by-layer Qwen3.5 reference built on the HuggingFace transformers modules.

Weights come from the float16 dequant cache (tools/gguf_f16_cache.py) one decoder layer at a time,
so the whole 9B model never has to sit in RAM. Prints the hidden RMS after every layer (diffable
against infervk-lm's INFERVK_LM_DEBUG trace) and writes the final logits.

  python tools/qwen35_hf_ref.py <model.gguf> <ids> <logits out> --cache <dir> [--rms]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from gguf_probe import load as load_meta
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5TextRotaryEmbedding

torch.set_num_threads(12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('ids')
    ap.add_argument('out')
    ap.add_argument('--cache', required=True)
    ap.add_argument('--rms', action='store_true')
    ap.add_argument('--dump', default=None, help='dir to save per-layer hidden states')
    ap.add_argument('--stop-at', type=int, default=None, help='stop after layer N (no logits)')
    ap.add_argument('--hidden-out', default=None, help='write final normalised hidden states (T, D) f32')
    a = ap.parse_args()
    ids = [int(v) for v in a.ids.split(',')]
    T = len(ids)
    f, kv, ts, off, ver = load_meta(a.model)
    arch = kv['general.architecture']
    L = kv[arch + '.block_count']
    D = kv[arch + '.embedding_length']
    eps = kv[arch + '.attention.layer_norm_rms_epsilon']
    interval = kv[arch + '.full_attention_interval']

    cfg = Qwen3_5TextConfig(
        num_hidden_layers=L, hidden_size=D, intermediate_size=kv[arch + '.feed_forward_length'],
        num_attention_heads=kv[arch + '.attention.head_count'],
        num_key_value_heads=kv[arch + '.attention.head_count_kv'],
        head_dim=kv[arch + '.attention.key_length'],
        rms_norm_eps=eps,
        rope_parameters={'rope_type': 'default', 'rope_theta': kv[arch + '.rope.freq_base'],
                         'partial_rotary_factor': kv[arch + '.rope.dimension_count'] / kv[arch + '.attention.key_length'],
                         'mrope_section': [11, 11, 10], 'mrope_interleaved': True},
        full_attention_interval=interval,
    )

    cache = a.cache

    def w(n):
        return torch.from_numpy(np.asarray(np.load(os.path.join(cache, n + '.npy'), mmap_mode='r'), dtype=np.float32))

    def layer_sd(l):
        p = 'blk.%d.' % l
        sd = {
            'input_layernorm.weight': w(p + 'attn_norm.weight') - 1.0,
            'post_attention_layernorm.weight': w(p + 'post_attention_norm.weight') - 1.0,
            'mlp.gate_proj.weight': w(p + 'ffn_gate.weight'),
            'mlp.up_proj.weight': w(p + 'ffn_up.weight'),
            'mlp.down_proj.weight': w(p + 'ffn_down.weight'),
        }
        if (l + 1) % interval != 0:
            a_log = w(p + 'ssm_a').reshape(-1)
            sd.update({
                'linear_attn.in_proj_qkv.weight': w(p + 'attn_qkv.weight'),
                'linear_attn.in_proj_z.weight': w(p + 'attn_gate.weight'),
                'linear_attn.in_proj_b.weight': w(p + 'ssm_beta.weight'),
                'linear_attn.in_proj_a.weight': w(p + 'ssm_alpha.weight'),
                'linear_attn.conv1d.weight': w(p + 'ssm_conv1d.weight').reshape(8192, 1, 4),
                'linear_attn.dt_bias': w(p + 'ssm_dt.bias').reshape(32),
                'linear_attn.A_log': torch.log(-a_log),
                'linear_attn.norm.weight': w(p + 'ssm_norm.weight').reshape(128),
                'linear_attn.out_proj.weight': w(p + 'ssm_out.weight'),
            })
        else:
            sd.update({
                'self_attn.q_proj.weight': w(p + 'attn_q.weight'),
                'self_attn.k_proj.weight': w(p + 'attn_k.weight'),
                'self_attn.v_proj.weight': w(p + 'attn_v.weight'),
                'self_attn.o_proj.weight': w(p + 'attn_output.weight'),
                'self_attn.q_norm.weight': w(p + 'attn_q_norm.weight') - 1.0,
                'self_attn.k_norm.weight': w(p + 'attn_k_norm.weight') - 1.0,
            })
        return sd

    emb = w('token_embd.weight')[ids]                                   # [T, D]
    rotary = Qwen3_5TextRotaryEmbedding(cfg)
    pos_ids = torch.arange(T).view(1, 1, T).expand(3, 1, T)
    cos, sin = rotary(emb[None], pos_ids)
    cos, sin = cos[0], sin[0]                                          # [T, rot]
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
        np.save(os.path.join(a.dump, 'emb.npy'), emb.numpy())

    # additive causal mask for the full-attention layers (linear layers take None: no padding)
    cmask = torch.full((1, 1, T, T), float('-inf'))
    cmask = torch.triu(cmask, diagonal=1)

    x = emb
    n_layers = L if a.stop_at is None else a.stop_at + 1
    for l in range(n_layers):
        layer = Qwen3_5DecoderLayer(cfg, l)
        layer.load_state_dict(layer_sd(l), strict=True)
        layer.eval()
        with torch.no_grad():
            mask = cmask if (l + 1) % interval == 0 else None
            x = layer(x[None], position_embeddings=(cos[None], sin[None]), attention_mask=mask)[0]
        if a.rms:
            print('  L%d x rms %.6f' % (l, float(x.pow(2).mean().sqrt())), flush=True)
        if a.dump:
            np.save(os.path.join(a.dump, 'L%02d.npy' % l), x.numpy())
        del layer

    if a.stop_at is not None:
        return
    on = w('output_norm.weight') - 1.0
    if a.hidden_out:
        hall = x / torch.sqrt((x * x).mean(-1, keepdim=True) + eps) * (1.0 + on)
        hall.numpy().astype(np.float32).tofile(a.hidden_out)
    xn = x[-1] / torch.sqrt((x[-1] * x[-1]).mean() + eps) * (1.0 + on)
    nvocab = 248320
    logits = np.zeros(nvocab, dtype=np.float32)
    for v0 in range(0, nvocab, 8192):
        v1 = min(nvocab, v0 + 8192)
        wr = w('output.weight')[v0:v1]
        logits[v0:v1] = (xn @ wr.T).numpy()
    logits.tofile(a.out)
    print('hf ref argmax=%d rms=%.6f' % (int(np.argmax(logits)), float(np.sqrt((logits.astype(np.float64) ** 2).mean()))))


if __name__ == '__main__':
    main()
