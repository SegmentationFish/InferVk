import struct, math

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


def q8(name, pfx=PRE):
    dims, ty, off = ts[pfx + name]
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


eng = rd('build/dbg_emb.f32')
te = q8('embeddings.token_embedding.weight')
pos = q8('embeddings.position_embedding.weight')
print('ids', IDS)
for t in range(8):
    row = eng[t * D:(t + 1) * D]
    tid = IDS[t] if t < len(IDS) else 49407
    tr = [te[tid * D + j] + pos[t * D + j] for j in range(D)]
    # try neighbouring ids
    best = None
    for cand in [tid, tid - 1, tid + 1]:
        cr = [te[cand * D + j] + pos[t * D + j] for j in range(D)]
        e = math.sqrt(sum((row[j] - cr[j]) ** 2 for j in range(D)) / D)
        if best is None or e < best[0]: best = (e, cand)
    print('tok%2d id %5d eng rms %.5f  ref rms %.5f  bestid %5d err %.5f' %
          (t, tid, math.sqrt(sum(x * x for x in row) / D), math.sqrt(sum(x * x for x in tr) / D), best[1], best[0]))
# 找 eng tok0 最匹配的 vocab 行
row = eng[0:D]
sub = [i for i in [49406, 320, 13717, 525, 10625, 49407]]
print('tok0 vs 49406 err %.5f' % math.sqrt(sum((row[j] - te[49406 * D + j] - pos[j]) ** 2 for j in range(D)) / D))
print('tok0 vs 320+badpad err %.5f' % math.sqrt(sum((row[j] - te[320 * D + j] - pos[j]) ** 2 for j in range(D)) / D))
