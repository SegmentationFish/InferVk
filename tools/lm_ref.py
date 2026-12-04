import sys, struct, math
import numpy as np
sys.path.insert(0, 'tools')
from gguf_probe import load, GGML_SIZES


def read_tensor(f, t, dataoff, kv):
    ne = 1
    for d in t['dims']:
        ne *= d
    align = kv.get('general.alignment', 32)
    f.seek(dataoff + t['offset'])
    ty = t['type']
    if ty == 0:
        a = np.frombuffer(f.read(ne * 4), dtype='<f4').astype(np.float64)
    elif ty == 8:
        raw = f.read(ne // 32 * 34)
        a = np.zeros(ne, dtype=np.float64)
        for b in range(ne // 32):
            blk = raw[b * 34:(b + 1) * 34]
            d = np.frombuffer(blk[:2], dtype='<f2')[0].astype(np.float64)
            q = np.frombuffer(blk[2:], dtype=np.int8).astype(np.float64)
            a[b * 32:(b + 1) * 32] = d * q
    else:
        raise SystemExit('unsupported type %d in %s' % (ty, t['name']))
    rows = 1
    for d in t['dims'][1:]:
        rows *= d
    return a.reshape(rows, t['dims'][0])


def rms(x, w, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def rope(x, pos, theta, rot):
    half = rot // 2
    inv = theta ** (-2.0 * np.arange(half) / rot)
    ang = pos * inv
    c, s = np.cos(ang), np.sin(ang)
    a = x[..., :half].copy()
    b = x[..., half:rot].copy()
    x[..., :half] = a * c - b * s
    x[..., half:rot] = b * c + a * s
    return x


def forward(path, ids):
    f, kv, tensors, dataoff, ver = load(path)
    T = {t['name']: read_tensor(f, t, dataoff, kv) for t in tensors}
    arch = kv['general.architecture']
    L = kv[arch + '.block_count']
    D = kv[arch + '.embedding_length']
    NH = kv[arch + '.attention.head_count']
    NKV = kv[arch + '.attention.head_count_kv']
    HD = kv.get(arch + '.attention.key_length', D // NH)
    eps = kv.get(arch + '.attention.layer_norm_rms_epsilon', 1e-6)
    theta = kv.get(arch + '.rope.freq_base', 10000.0)
    n_exp = kv.get(arch + '.expert_count', 0)
    topk = kv.get(arch + '.expert_used_count', 0)
    n_shared = kv.get(arch + '.expert_shared_count', 0)
    E = kv.get(arch + '.expert_feed_forward_length', 0)

    x = T['token_embd.weight'][ids[0]].copy()
    K = [[None] * 0 for _ in range(L)]
    V = [[None] * 0 for _ in range(L)]
    logits = None
    for pos, tid in enumerate(ids):
        if pos:
            x = T['token_embd.weight'][tid].copy()
        for l in range(L):
            p = 'blk.%d.' % l
            h = rms(x, T[p + 'attn_norm.weight'], eps)
            q = h @ T[p + 'attn_q.weight'].T
            k = h @ T[p + 'attn_k.weight'].T
            v = h @ T[p + 'attn_v.weight'].T
            q = q.reshape(NH, HD)
            k = k.reshape(NKV, HD)
            rope(q, pos, theta, HD)
            rope(k, pos, theta, HD)
            K[l].append(k)
            V[l].append(v.reshape(NKV, HD))
            Ks = np.stack(K[l])
            Vs = np.stack(V[l])
            out = np.zeros((NH, HD))
            for hh in range(NH):
                kvh = hh // (NH // NKV)
                sc = Ks[:, kvh, :] @ q[hh] / math.sqrt(HD)
                sc = sc - sc.max()
                pr = np.exp(sc)
                pr /= pr.sum()
                if __import__('os').environ.get('LM_REF_DEBUG') and l == 0 and hh == 0 and sc.size > 1:
                    print('  q %+.5f %+.5f %+.5f %+.5f  k0 %+.5f %+.5f k1 %+.5f %+.5f' % (q[0][0], q[0][1], q[0][2], q[0][3], Ks[0][kvh][0], Ks[0][kvh][1], Ks[1][kvh][0], Ks[1][kvh][1]))
                    print('  L0 attn pos %d len %d scores %.5f %.5f probs %.5f %.5f' % (pos, int(sc.size), float(sc[0]), float(sc[1]), float(pr[0]), float(pr[1])))
                out[hh] = pr @ Vs[:, kvh, :]
            attn = out.reshape(-1) @ T[p + 'attn_output.weight'].T
            x = x + attn
            h2 = np.ravel(rms(x, T[p + 'ffn_norm.weight'], eps))
            if n_exp:
                rl = np.ravel(h2 @ T[p + 'ffn_gate_inp.weight'].T)
                pr = np.exp(rl - rl.max())
                pr /= pr.sum()
                if __import__('os').environ.get('LM_REF_DEBUG') and l == 0 and hh == 0 and sc.size > 1:
                    print('  q %+.5f %+.5f %+.5f %+.5f  k0 %+.5f %+.5f k1 %+.5f %+.5f' % (q[0][0], q[0][1], q[0][2], q[0][3], Ks[0][kvh][0], Ks[0][kvh][1], Ks[1][kvh][0], Ks[1][kvh][1]))
                    print('  L0 attn pos %d len %d scores %.5f %.5f probs %.5f %.5f' % (pos, int(sc.size), float(sc[0]), float(sc[1]), float(pr[0]), float(pr[1])))
                idx = np.argsort(-pr)[:topk]
                w = pr[idx]
                w = w / w.sum()
                acc = np.zeros(D)
                for e, ww in zip(idx, w):
                    g = T[p + 'ffn_gate_exps.weight'][e * E:(e + 1) * E]
                    u = T[p + 'ffn_up_exps.weight'][e * E:(e + 1) * E]
                    dn = T[p + 'ffn_down_exps.weight'][e * D:(e + 1) * D]
                    acc += ww * ((h2 @ g.T) / (1 + np.exp(-(h2 @ g.T))) * (h2 @ u.T)) @ dn.T
                if n_shared:
                    g = T[p + 'ffn_gate_shexp.weight']
                    u = T[p + 'ffn_up_shexp.weight']
                    dn = T[p + 'ffn_down_shexp.weight']
                    z = h2 @ g.T
                    acc += ((z / (1 + np.exp(-z))) * (h2 @ u.T)) @ dn.T
                x = x + acc
            else:
                z = h2 @ T[p + 'ffn_gate.weight'].T
                x = x + ((z / (1 + np.exp(-z))) * (h2 @ T[p + 'ffn_up.weight'].T)) @ T[p + 'ffn_down.weight'].T
            if __import__('os').environ.get('LM_REF_DEBUG'):
                xv = np.asarray(x).ravel()
                print('  L%d x rms %.6f first %.6f %.6f' % (l, float(np.sqrt((xv**2).mean())), float(xv[0]), float(xv[1])))
        logits = rms(x, T['output_norm.weight'], eps) @ T['output.weight'].T
    return np.asarray(logits, dtype=np.float32)


if __name__ == '__main__':
    path = sys.argv[1]
    ids = [int(v) for v in sys.argv[2].split(',')]
    out = sys.argv[3]
    lg = forward(path, ids)
    lg.tofile(out)
    print('ref logits: n=%d rms=%.6f argmax=%d' % (lg.size, float(np.sqrt((lg.astype(np.float64) ** 2).mean())), int(np.argmax(lg))))
