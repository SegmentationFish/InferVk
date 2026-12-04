import struct, math, sys

GG = 'E:/sdvkmodel/models/hassaku-xl/hassakuXLSfwNsfw_betaV06-Lightning.q8_0.gguf'
PRE = 'cond_stage_model.transformer.text_model.'
D = 768
IDS = [49406, 320, 13717, 525, 320, 10625, 49407]

f = open(GG, 'rb')
f.read(4); f.read(4)
nt = struct.unpack('<Q', f.read(8))[0]
nkv = struct.unpack('<Q', f.read(8))[0]
ts = {}
for _ in range(nt):
    n = struct.unpack('<Q', f.read(8))[0]
    name = f.read(n).decode()
    nd = struct.unpack('<I', f.read(4))[0]
    dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
    ty = struct.unpack('<I', f.read(4))[0]
    off = struct.unpack('<Q', f.read(8))[0]
    ts[name] = (dims, ty, off)
data = (f.tell() + 31) // 32 * 32


def q8(name):
    dims, ty, off = ts[PRE + name]
    n = 1
    for d in dims: n *= d
    f.seek(data + off)
    nb = n // 32
    out = []
    for _ in range(nb):
        sc = struct.unpack('<e', f.read(2))[0]
        qs = struct.unpack('<32b', f.read(32))
        out.extend([c * sc for c in qs])
    return out


def rd(p):
    a = open(p, 'rb').read()
    return list(struct.unpack('<%df' % (len(a) // 4), a))


def rms(v):
    return math.sqrt(sum(x * x for x in v) / len(v))


def corr(a, b):
    n = len(a)
    ma = sum(a) / n; mb = sum(b) / n
    sa = sum((x - ma) ** 2 for x in a); sb = sum((x - mb) ** 2 for x in b)
    if sa == 0 or sb == 0: return float('nan')
    return sum((a[i] - ma) * (b[i] - mb) for i in range(n)) / math.sqrt(sa * sb)


te = q8('embeddings.token_embedding.weight')
pos = q8('embeddings.position_embedding.weight')

ref = [0.0] * (77 * D)
for i in range(77):
    tid = IDS[i] if i < len(IDS) else 49407
    for j in range(D): ref[i * D + j] = te[tid * D + j]
for i in range(77):
    for j in range(D): ref[i * D + j] += pos[i * D + j]
eng = rd('build/dbg_emb.f32')
print('emb   ref rms %.5f  eng rms %.5f  corr %.6f' % (rms(ref), rms(eng), corr(ref, eng)))

def ln(v, w, b):
    out = [0.0] * len(v)
    for i in range(len(v) // D):
        s = v[i * D:(i + 1) * D]
        mu = sum(s) / D
        var = sum((a - mu) ** 2 for a in s) / D
        inv = 1.0 / math.sqrt(var + 1e-5)
        for j in range(D): out[i * D + j] = (s[j] - mu) * inv * w[j] + b[j]
    return out

w1 = q8('encoder.layers.0.layer_norm1.weight')
b1 = q8('encoder.layers.0.layer_norm1.bias')
r1 = ln(ref, w1, b1)
e1 = rd('build/dbg_t1_ln1.f32')
print('ln1   ref rms %.5f  eng rms %.5f  corr %.6f' % (rms(r1), rms(e1), corr(r1, e1)))
print('      ref tok0..5 %s' % [round(rms(r1[t*D:(t+1)*D]), 4) for t in range(6)])
print('      eng tok0..5 %s' % [round(rms(e1[t*D:(t+1)*D]), 4) for t in range(6)])

Wq = q8('encoder.layers.0.self_attn.q_proj.weight')
bq = q8('encoder.layers.0.self_attn.q_proj.bias')


def lin(v, w, rows, cols):
    n = len(v) // cols
    res = [0.0] * (n * rows)
    for i in range(n):
        vi = i * cols
        for o in range(rows):
            s = 0.0; wo = o * cols
            for j in range(cols): s += v[vi + j] * w[wo + j]
            res[i * rows + o] = s
    return res


rq = lin(r1, Wq, D, D)
rq = [rq[i] + bq[i % D] for i in range(len(rq))]
eq = rd('build/dbg_t1_q.f32')
print('q     ref rms %.5f  eng rms %.5f  corr %.6f' % (rms(rq), rms(eq), corr(rq, eq)))

etok = rd('build/dbg_emb_tok.f32')
epos = rd('build/dbg_emb_pos.f32')
rtok = [0.0] * (77 * D)
for i in range(77):
    tid = IDS[i] if i < len(IDS) else 49407
    for j in range(D): rtok[i * D + j] = te[tid * D + j]
print('tok   ref rms %.5f  eng rms %.5f  corr %.6f' % (rms(rtok), rms(etok), corr(rtok, etok)))
print('      ref tok0..8 %s' % [round(rms(rtok[t*D:(t+1)*D]), 5) for t in range(9)])
print('      eng tok0..8 %s' % [round(rms(etok[t*D:(t+1)*D]), 5) for t in range(9)])
print('pos   ref rms %.5f  eng rms %.5f  corr %.6f' % (rms(pos), rms(epos), corr(pos, epos)))
