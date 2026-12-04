import struct, math

GG = 'E:/sdvkmodel/models/hassaku-xl/hassakuXLSfwNsfw_betaV06-Lightning.q8_0.gguf'
PRE = 'cond_stage_model.transformer.text_model.'
D = 768
H = 12
HD = 64
N = 77
IDS = [49406, 320, 13717, 525, 320, 10625, 49407]

f = open(GG, 'rb')
f.read(4); f.read(4)
nt = struct.unpack('<Q', f.read(8))[0]
struct.unpack('<Q', f.read(8))[0]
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
    out = []
    for _ in range(n // 32):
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


def lin(v, w, rows, cols):
    cnt = len(v) // cols
    res = [0.0] * (cnt * rows)
    for i in range(cnt):
        vi = i * cols
        for o in range(rows):
            s = 0.0; wo = o * cols
            for j in range(cols): s += v[vi + j] * w[wo + j]
            res[i * rows + o] = s
    return res


def addb(v, b, rows):
    return [v[i] + b[i % rows] for i in range(len(v))]


L = 0
lp = 'encoder.layers.%d.' % L
q = rd('build/dbg_t1_q.f32')
k = addb(lin(rd('build/dbg_t1_ln1.f32'), q8(lp + 'self_attn.k_proj.weight'), D, D), q8(lp + 'self_attn.k_proj.bias'), D)
v = addb(lin(rd('build/dbg_t1_ln1.f32'), q8(lp + 'self_attn.v_proj.weight'), D, D), q8(lp + 'self_attn.v_proj.bias'), D)
print('k rms %.5f v rms %.5f' % (rms(k), rms(v)))

scale = 1.0 / math.sqrt(HD)
att = [0.0] * (N * D)
for h in range(H):
    o = h * HD
    for i in range(N):
        sc = []
        for j in range(N):
            s = 0.0
            for d in range(HD): s += q[i * D + o + d] * k[j * D + o + d]
            sc.append(s * scale)
        m = max(sc)
        ex = [math.exp(s - m) for s in sc]
        tot = sum(ex)
        for j in range(N):
            wgt = ex[j] / tot
            if wgt < 1e-9: continue
            for d in range(HD): att[i * D + o + d] += wgt * v[j * D + o + d]
print('att ref rms %.5f' % rms(att))
eatt = rd('build/dbg_t1_attn.f32')
print('att eng rms %.5f corr %.6f' % (rms(eatt), corr(att, eatt)))
for t in range(6):
    print('  tok%d ref %.5f eng %.5f' % (t, rms(att[t*D:(t+1)*D]), rms(eatt[t*D:(t+1)*D])))
o = addb(lin(att, q8(lp + 'self_attn.out_proj.weight'), D, D), q8(lp + 'self_attn.out_proj.bias'), D)
x1 = rd('build/dbg_emb.f32')
x1 = [x1[i] + o[i] for i in range(len(o))]
ex1 = rd('build/dbg_t1_x1.f32')
print('x1 ref rms %.5f eng rms %.5f corr %.6f' % (rms(x1), rms(ex1), corr(x1, ex1)))
