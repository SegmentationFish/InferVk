import struct, os, sys

def readInfo(path):
    f = open(path, 'rb')
    f.read(4)
    ver = struct.unpack('<I', f.read(4))[0]
    nt = struct.unpack('<Q', f.read(8))[0]
    nkv = struct.unpack('<Q', f.read(8))[0]
    kv = {}
    for _ in range(nkv):
        n = struct.unpack('<Q', f.read(8))[0]
        k = f.read(n).decode()
        t = struct.unpack('<I', f.read(4))[0]
        if t == 8:
            m = struct.unpack('<Q', f.read(8))[0]
            kv[k] = f.read(m).decode()
        elif t == 9:
            et = struct.unpack('<I', f.read(4))[0]
            c = struct.unpack('<Q', f.read(8))[0]
            kv[k] = ('array', et, c)
            for _ in range(c):
                pass
        elif t == 4:
            kv[k] = struct.unpack('<I', f.read(4))[0]
        elif t == 5:
            kv[k] = struct.unpack('<i', f.read(4))[0]
        elif t == 6:
            kv[k] = struct.unpack('<f', f.read(4))[0]
        elif t == 0:
            kv[k] = struct.unpack('<B', f.read(1))[0]
        elif t == 7:
            kv[k] = struct.unpack('<B', f.read(1))[0]
        elif t == 10:
            kv[k] = struct.unpack('<Q', f.read(8))[0]
        elif t == 11:
            kv[k] = struct.unpack('<q', f.read(8))[0]
        elif t == 12:
            kv[k] = struct.unpack('<d', f.read(8))[0]
        else:
            raise Exception('kv type %d' % t)
    tensors = []
    for _ in range(nt):
        n = struct.unpack('<Q', f.read(8))[0]
        name = f.read(n).decode()
        nd = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        ty = struct.unpack('<I', f.read(4))[0]
        off = struct.unpack('<Q', f.read(8))[0]
        tensors.append((name, dims, ty, off))
    align = kv.get('general.alignment', 32)
    pos = f.tell()
    data = (pos + align - 1) // align * align
    return f, kv, tensors, data

def readF32(f, data, t):
    name, dims, ty, off = t
    if ty == 8:
        n = 1
        for d in dims: n *= d
        nb = n // 32
        f.seek(data + off)
        raw = f.read(nb * 34)
        out = []
        for b in range(nb):
            sc = struct.unpack('<e', raw[b * 34:b * 34 + 2])[0]
            q = struct.unpack('<32b', raw[b * 34 + 2:b * 34 + 34])
            out.extend([c * sc for c in q])
        return out
    if ty == 1:
        n = 1
        for d in dims: n *= d
        f.seek(data + off)
        return struct.unpack('<%de' % n, f.read(n * 2))
    if ty == 0:
        n = 1
        for d in dims: n *= d
        f.seek(data + off)
        return struct.unpack('<%df' % n, f.read(n * 4))
    raise Exception('type %d' % ty)

def bpe(vocab, merges, word):
    syms = list(word[:-1]) + [word[-1] + '</w>']
    while len(syms) > 1:
        best = None; bi = 0
        for i in range(len(syms) - 1):
            r = merges.get((syms[i], syms[i + 1]))
            if r is not None and (best is None or r < best):
                best = r; bi = i
        if best is None: break
        syms[bi] += syms[bi + 1]
        del syms[bi + 1]
    ids = []
    for s in syms:
        if s in vocab: ids.append(vocab[s])
    return ids

def loadTok(tdir):
    import json
    v = json.load(open(os.path.join(tdir, 'vocab.json'), encoding='utf-8'))
    m = {}
    with open(os.path.join(tdir, 'merges.txt'), encoding='utf-8') as f:
        r = 0
        for line in f:
            line = line.rstrip('\n')
            if not line or line.startswith('#'): continue
            a, b = line.split(' ')
            m[(a, b)] = r; r += 1
    return v, m

def main():
    path = sys.argv[1]
    f, kv, tensors, data = readInfo(path)
    byname = {t[0]: t for t in tensors}
    print('tensors', len(tensors), 'kv', len(kv))
    v1, m1 = loadTok(sys.argv[2])
    text = sys.argv[3]
    words = text.lower().split()
    ids = [49406]
    for w in words:
        ids += bpe(v1, m1, w)
    ids += [49407]
    print('ids', ids)
    import math
    e = readF32(f, data, byname['cond_stage_model.transformer.text_model.embeddings.token_embedding.weight'])
    print('token_emb len', len(e), 'sample', e[:4])
    E = 768
    x = [0.0] * (77 * E)
    for i, tid in enumerate(ids[:77]):
        for j in range(E):
            x[i * E + j] = e[tid * E + j]
    pos = readF32(f, data, byname['cond_stage_model.transformer.text_model.embeddings.position_embedding.weight'])
    for i in range(77):
        for j in range(E):
            x[i * E + j] += pos[i * E + j]
    def rms(v):
        return math.sqrt(sum(a * a for a in v) / len(v))
    print('after emb rms', rms(x))
    def ln(v, w, b, n):
        out = [0.0] * len(v)
        for i in range(len(v) // n):
            s = v[i*n:(i+1)*n]
            mu = sum(s) / n
            var = sum((a - mu) ** 2 for a in s) / n
            inv = 1.0 / math.sqrt(var + 1e-5)
            for j in range(n):
                out[i*n+j] = (s[j] - mu) * inv * w[j] + b[j]
        return out
    def lin(v, w, rows, cols):
        out = [0.0] * (len(v)//cols)
        n = len(v)//cols
        res = [0.0]*(n*rows)
        for i in range(n):
            for o in range(rows):
                s = 0.0
                wo = o*cols
                vi = i*cols
                for j in range(cols):
                    s += v[vi+j]*w[wo+j]
                res[i*rows+o] = s
        return res
    pre = 'cond_stage_model.transformer.text_model.'
    for L in range(12):
        p = pre + 'encoder.layers.%d.' % L
        w = readF32(f, data, byname[p + 'layer_norm1.weight'])
        bb = readF32(f, data, byname[p + 'layer_norm1.bias'])
        n1 = ln(x, w, bb, E)
        q = lin(n1, readF32(f, data, byname[p + 'self_attn.q_proj.weight']), E, E)
        k = lin(n1, readF32(f, data, byname[p + 'self_attn.k_proj.weight']), E, E)
        vv = lin(n1, readF32(f, data, byname[p + 'self_attn.v_proj.weight']), E, E)
        heads = 12; hd = 64
        attn = [0.0]*(77*E)
        for h in range(heads):
            for i in range(77):
                sc = []
                for j in range(77):
                    s = 0.0
                    for d in range(hd):
                        s += q[i*E+h*hd+d]*k[j*E+h*hd+d]
                    sc.append(s/math.sqrt(hd))
                mx = max(sc)
                ex = [math.exp(s-mx) for s in sc]
                tot = sum(ex)
                for j in range(77):
                    wgt = ex[j]/tot
                    for d in range(hd):
                        attn[i*E+h*hd+d] += wgt*vv[j*E+h*hd+d]
        a = lin(attn, readF32(f, data, byname[p + 'self_attn.out_proj.weight']), E, E)
        x = [x[i]+a[i] for i in range(len(x))]
        print('L%d after attn rms' % L, rms(x))
        w = readF32(f, data, byname[p + 'layer_norm2.weight'])
        bb = readF32(f, data, byname[p + 'layer_norm2.bias'])
        n2 = ln(x, w, bb, E)
        h1 = lin(n2, readF32(f, data, byname[p + 'mlp.fc1.weight']), 3072, E)
        h1 = [0.0] * (77*3072) if False else h1
        # quick gelu
        import math as _m
        h1 = [0.5*a*(1+_m.tanh(0.7978845608028654*(a+0.044715*a*a*a))) for a in h1]
        h2 = lin(h1, readF32(f, data, byname[p + 'mlp.fc2.weight']), E, 3072)
        x = [x[i]+h2[i] for i in range(len(x))]
        print('L%d after mlp rms' % L, rms(x))
    w = readF32(f, data, byname[pre + 'final_layer_norm.weight'])
    bb = readF32(f, data, byname[pre + 'final_layer_norm.bias'])
    x = ln(x, w, bb, E)
    print('final rms', rms(x))
    tf = open('ref_te_cond.f32', 'wb')
    tf.write(struct.pack('<%df' % len(x), *x))
    tf.close()
    print('wrote ref_te_cond.f32')

main()
