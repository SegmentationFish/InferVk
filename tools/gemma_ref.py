import sys, struct, math, argparse
import numpy as np
sys.path.insert(0, 'tools')
from gguf_probe import load


def blocks(raw, nb, size):
    return np.frombuffer(raw, dtype=np.uint8, count=nb * size).reshape(nb, size)


def deq(raw, ty, ne):
    if ty == 0:
        return np.frombuffer(raw, dtype='<f4', count=ne).astype(np.float32)
    if ty == 8:
        nb = ne // 32
        b = blocks(raw, nb, 34)
        d = b[:, 0:2].copy().view('<f2').ravel().astype(np.float32)
        q = b[:, 2:34].copy().view(np.int8).astype(np.float32)
        return (d[:, None] * q).reshape(-1)
    if ty in (12, 13):
        bb, QK = (144, 256) if ty == 12 else (176, 256)
        nb = ne // QK
        b = blocks(raw, nb, bb)
        d = b[:, 0:2].copy().view('<f2').ravel().astype(np.float32)
        dmin = b[:, 2:4].copy().view('<f2').ravel().astype(np.float32)
        sc = b[:, 4:16].astype(np.int32)
        out = np.zeros((nb, 256), np.float32)
        if ty == 12:
            qs = b[:, 16:144].astype(np.int32)
        else:
            qh = b[:, 16:48].astype(np.int32)
            qs = b[:, 48:176].astype(np.int32)
        for is_ in range(8):
            if is_ < 4:
                scv = sc[:, is_] & 63
                mnv = sc[:, is_ + 4] & 63
            else:
                scv = (sc[:, is_ + 4] & 0xF) | ((sc[:, is_ - 4] >> 6) << 4)
                mnv = (sc[:, is_ + 4] >> 4) | ((sc[:, is_] >> 6) << 4)
            g, hf = is_ // 2, is_ % 2
            q = (qs[:, g * 32:(g + 1) * 32] >> (4 * hf)) & 0xF
            if ty == 13:
                hi = (qh[:, :32] >> (2 * g + hf)) & 1
                q = q | (hi << 4)
            o = out[:, g * 64 + hf * 32: g * 64 + hf * 32 + 32]
            o[:] = d[:, None] * scv[:, None] * q.astype(np.float32) - dmin[:, None] * mnv[:, None]
        return out.reshape(-1)
    if ty == 14:
        nb = ne // 256
        b = blocks(raw, nb, 210)
        ql = b[:, :128].astype(np.int32)
        qh = b[:, 128:192].astype(np.int32)
        sc = b[:, 192:208].copy().view(np.int8).astype(np.int32)
        d = b[:, 208:210].copy().view('<f2').ravel().astype(np.float32)
        out = np.zeros((nb, 256), np.float32)
        for half in range(2):
            for quad in range(4):
                for l in range(32):
                    lo = ql[:, half * 64 + (quad % 2) * 32 + l]
                    nib = (lo & 0xF) if quad < 2 else (lo >> 4)
                    hi = (qh[:, half * 32 + l] >> (2 * quad)) & 3
                    q = (nib | (hi << 4)) - 32
                    idx = half * 8 + 2 * quad + (l // 16)
                    out[:, half * 128 + quad * 32 + l] = d * sc[:, idx] * q
        return out.reshape(-1)
    raise SystemExit('type %d unsupported' % ty)


class Model:
    def __init__(self, path):
        self.f, self.kv, self.ts, self.dataoff, _ = load(path)
        self.by = {t['name']: t for t in self.ts}
        a = self.kv['general.architecture']
        self.a = a
        self.D = self.kv[a + '.embedding_length']
        self.L = self.kv[a + '.block_count']
        self.NH = self.kv[a + '.attention.head_count']
        self.NKV = self.kv[a + '.attention.head_count_kv']
        self.HD = self.kv.get(a + '.attention.key_length', self.D // self.NH)
        self.eps = self.kv.get(a + '.attention.layer_norm_rms_epsilon', 1e-6)
        self.theta = self.kv.get(a + '.rope.freq_base', 10000.0)
        self.swa = self.kv.get(a + '.attention.sliding_window', 0)
        self.rs = self.kv.get(a + '.rope.scaling.factor', 1.0)

    def raw(self, name, rowoff=0, rows=None):
        t = self.by[name]
        dims = t['dims']
        ne = 1
        for d in dims:
            ne *= d
        total_rows = ne // dims[0]
        rb = self._rowbytes(t, dims[0])
        if rows is None:
            rows = total_rows
        off = self.dataoff + t['offset'] + rowoff * rb
        self.f.seek(off)
        raw = self.f.read(rows * rb)
        a = deq(raw, t['type'], rows * dims[0])
        return a.reshape(rows, dims[0])

    def _rowbytes(self, t, cols):
        ty = t['type']
        if ty == 0:
            return cols * 4
        if ty == 8:
            return cols // 32 * 34
        if ty == 12:
            return cols // 256 * 144
        if ty == 13:
            return cols // 256 * 176
        if ty == 14:
            return cols // 256 * 210
        raise SystemExit('rowbytes type %d' % ty)


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rope(x, pos0, theta, factor, rot):
    T, H, HD = x.shape
    half = rot // 2
    inv = theta ** (-2.0 * np.arange(half) / rot)
    p = (pos0 + np.arange(T)) / factor
    ang = p[:, None] * inv[None, :]
    c, s = np.cos(ang), np.sin(ang)
    a = x[..., :half].copy()
    b = x[..., half:rot].copy()
    x[..., :half] = a * c[:, None, :] - b * s[:, None, :]
    x[..., half:rot] = b * c[:, None, :] + a * s[:, None, :]
    return x


def gelu(v):
    return 0.5 * v * (1.0 + np.tanh(0.7978845608028654 * (v + 0.044715 * v ** 3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--ids', required=True)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--offset', type=int, default=1)
    ap.add_argument('--no-embed-scale', action='store_true')
    ap.add_argument('--dump')
    a = ap.parse_args()

    m = Model(a.model)
    ids = [int(v) for v in a.ids.split(',')]
    T = len(ids)
    off = float(a.offset)
    rows = np.stack([m.raw('token_embd.weight', i, 1)[0] for i in ids])
    if not a.no_embed_scale:
        rows = rows * math.sqrt(m.D)
    x = rows.astype(np.float64)
    print('embed rms %.5f' % np.sqrt((x ** 2).mean()))

    for l in range(min(a.layers, m.L)):
        p = 'blk.%d.' % l
        gn = lambda n: (m.raw(p + n).ravel() + off)
        h = rms(x, gn('attn_norm.weight'), m.eps)
        q = h @ m.raw(p + 'attn_q.weight').T
        k = h @ m.raw(p + 'attn_k.weight').T
        v = h @ m.raw(p + 'attn_v.weight').T
        q = q.reshape(T, m.NH, m.HD)
        k = k.reshape(T, m.NKV, m.HD)
        q = rms(q, gn('attn_q_norm.weight'), m.eps)
        k = rms(k, gn('attn_k_norm.weight'), m.eps)
        local = (l + 1) % 6 != 0
        theta = 10000.0 if local else m.theta
        factor = 1.0 if local else m.rs
        rope(q, 0, theta, factor, m.HD)
        rope(k, 0, theta, factor, m.HD)
        scale = 1.0 / math.sqrt(m.HD)
        out = np.zeros((T, m.NH, m.HD))
        for hh in range(m.NH):
            kvh = hh // (m.NH // m.NKV)
            sc = q[:, hh, :] @ k[:, kvh, :].T * scale
            mask = np.triu(np.ones((T, T), bool), 1)
            if local and m.swa and T > m.swa:
                mask |= (np.arange(T)[None, :] < np.arange(T)[:, None] - m.swa + 1)
            sc = np.where(mask, -np.inf, sc)
            sc = sc - sc.max(-1, keepdims=True)
            pr = np.exp(sc)
            pr /= pr.sum(-1, keepdims=True)
            out[:, hh, :] = pr @ v.reshape(T, m.NKV, m.HD)[:, kvh, :]
        attn = out.reshape(T, -1) @ m.raw(p + 'attn_output.weight').T
        attn = rms(attn, gn('post_attention_norm.weight'), m.eps)
        x = x + attn
        h2 = rms(x, gn('ffn_norm.weight'), m.eps)
        f = (gelu(h2 @ m.raw(p + 'ffn_gate.weight').T) * (h2 @ m.raw(p + 'ffn_up.weight').T)) @ m.raw(p + 'ffn_down.weight').T
        f = rms(f, gn('post_ffw_norm.weight'), m.eps)
        x = x + f
        print('L%d x rms %.5f' % (l, np.sqrt((x ** 2).mean())))
        if a.dump and l == 0:
            x.astype(np.float32).tofile(a.dump)


if __name__ == '__main__':
    main()
