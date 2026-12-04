import struct, math

GG = 'E:/sdvkmodel/models/hassaku-xl/hassakuXLSfwNsfw_betaV06-Lightning.q8_0.gguf'
PRE = 'cond_stage_model.transformer.text_model.'
D = 768
H = 12
HD = 64
N = 77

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


def rms(v): return math.sqrt(sum(x * x for x in v) / len(v))


def corr(a, b):
    n = len(a); ma = sum(a) / n; mb = sum(b) / n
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


def addb(v, b, rows): return [v[i] + b[i % rows] for i in range(len(v))]


lp = 'encoder.layers.0.'
ln1 = rd('build/dbg_t1_ln1.f32')
q = rd('build/dbg_t1_q.f32')
k = addb(lin(ln1, q8(lp + 'self_attn.k_proj.weight'), D, D), q8(lp + 'self_attn.k_proj.bias'), D)
v = addb(lin(ln1, q8(lp + 'self_attn.v_proj.weight'), D, D), q8(lp + 'self_attn.v_proj.bias'), D)

# QK^T scores, head 0, first 8 tokens
sc = [[0.0] * N for _ in range(N)]
for i in range(8):
    row = []
    for j in range(N):
        s = 0.0
        for d in range(HD): s += q[i * D + d] * k[j * D + d]
        row.append(s / math.sqrt(HD))
    mx = max(row)
    ex = [math.exp(x - mx) for x in row]
    tot = sum(ex)
    print('head0 tok%d  top5 %s' % (i, sorted([(round(ex[j] / tot, 4), j) for j in range(N)], reverse=True)[:5]))

eng = rd('build/dbg_t1_attn.f32')
# reverse-engineer: for token 2, which column of V is the result closest to?
t = 2
out = eng[t * D:t * D + HD]
best = []
for j in range(N):
    vv = v[j * D:j * D + HD]
    na = math.sqrt(sum(x * x for x in out)); nb = math.sqrt(sum(x * x for x in vv))
    best.append((round(sum(out[i] * vv[i] for i in range(HD)) / (na * nb), 4), j))
best.sort(reverse=True)
print('eng tok2 head0 closest V rows', best[:5])
