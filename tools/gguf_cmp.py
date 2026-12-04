import struct, sys

def skipVal(f, et, cnt=1):
    out = []
    for _ in range(cnt):
        if et == 8:
            n = struct.unpack('<Q', f.read(8))[0]
            out.append(f.read(n).decode('utf-8', 'replace'))
        elif et == 9:
            raise Exception('nested array')
        elif et == 4:
            out.append(struct.unpack('<I', f.read(4))[0])
        elif et == 5:
            out.append(struct.unpack('<i', f.read(4))[0])
        elif et == 6:
            out.append(struct.unpack('<f', f.read(4))[0])
        elif et == 0 or et == 7:
            out.append(struct.unpack('<B', f.read(1))[0])
        elif et == 10:
            out.append(struct.unpack('<Q', f.read(8))[0])
        elif et == 11:
            out.append(struct.unpack('<q', f.read(8))[0])
        elif et == 12:
            out.append(struct.unpack('<d', f.read(8))[0])
        else:
            raise Exception('array elem type %d' % et)
    return out

def load(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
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
            kv[k] = skipVal(f, et, c)
        elif t == 4:
            kv[k] = struct.unpack('<I', f.read(4))[0]
        elif t == 5:
            kv[k] = struct.unpack('<i', f.read(4))[0]
        elif t == 6:
            kv[k] = struct.unpack('<f', f.read(4))[0]
        elif t == 0 or t == 7:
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
    return f, kv, {t[0]: t for t in tensors}, data

def readVec(f, data, t):
    name, dims, ty, off = t
    n = 1
    for d in dims: n *= d
    if ty == 0:
        f.seek(data + off)
        return list(struct.unpack('<%df' % n, f.read(n * 4)))
    if ty == 1:
        f.seek(data + off)
        return list(struct.unpack('<%de' % n, f.read(n * 2)))
    if ty == 8:
        nb = n // 32
        f.seek(data + off)
        raw = f.read(nb * 34)
        out = []
        for b in range(nb):
            sc = struct.unpack('<e', raw[b * 34:b * 34 + 2])[0]
            q = struct.unpack('<32b', raw[b * 34 + 2:b * 34 + 34])
            out.extend([c * sc for c in q])
        return out
    raise Exception('type %d (%s)' % (ty, name))

def shapeOf(dims, ty):
    if ty == 8 and len(dims) == 2:
        return dims[1], dims[0]
    if len(dims) == 2:
        return dims[1], dims[0]
    if len(dims) > 2:
        rows = dims[-1]
        cols = 1
        for d in dims[:-1]: cols *= d
        return rows, cols
    return dims[0], 1

if __name__ == '__main__':
    a = load(sys.argv[1])
    b = load(sys.argv[2])
    def norm(n):
        for pre in ('model.diffusion_model.', 'first_stage_model.'):
            if n.startswith(pre): return n[len(pre):]
        return n
    a = (a[0], a[1], {norm(k): v for k, v in a[2].items()}, a[3])
    b = (b[0], b[1], {norm(k): v for k, v in b[2].items()}, b[3])
    ka = set(a[2]); kb = set(b[2])
    print('only in A:', len(ka - kb), 'only in B:', len(kb - ka))
    for k in sorted(ka - kb)[:10]: print('  A', k)
    for k in sorted(kb - ka)[:10]: print('  B', k)
    common = sorted(ka & kb)
    print('common', len(common))
    import math
    bad = []
    for k in common:
        ta, tb = a[2][k], b[2][k]
        sa, sb = shapeOf(ta[1], ta[2]), shapeOf(tb[1], tb[2])
        va = readVec(a[0], a[3], ta)
        vb = readVec(b[0], b[3], tb)
        ma = sum(va) / len(va); mb = sum(vb) / len(vb)
        cmp = len(va) == len(vb)
        corr = 0.0
        if cmp:
            va2 = [x - ma for x in va]; vb2 = [x - mb for x in vb]
            den = math.sqrt(sum(x * x for x in va2) * sum(x * x for x in vb2))
            if den > 0: corr = sum(x * y for x, y in zip(va2, vb2)) / den
        if sa != sb or not cmp or abs(corr) < 0.9:
            bad.append((k, sa, sb, corr, len(va), len(vb)))
    print('mismatched', len(bad))
    for k, sa, sb, c, na, nb in bad[:40]:
        print('  %-60s A=%s B=%s corr=%.4f n=%d/%d' % (k, sa, sb, c, na, nb))
