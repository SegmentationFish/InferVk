import struct, sys, json

GGML_SIZES = {0:(1,4),1:(1,2),2:(1,4),3:(1,4),6:(1,2),7:(1,4),8:(32,34),9:(32,36),10:(256,84),
              11:(256,110),12:(256,144),13:(256,176),14:(256,210),15:(256,292),16:(256,66),17:(256,74),
              18:(256,98),19:(256,50),20:(256,58),21:(256,82),22:(256,76),23:(256,110),24:(1,1),
              25:(1,2),26:(1,4),27:(1,8),28:(1,8),29:(1,16),30:(1,2)}

SCALAR = {0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',8:'s',9:'a',10:'u',11:'i64',12:'f64'}

def rd(f, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack('<'+fmt, f.read(n))[0]

def rdstr(f):
    n = rd(f, 'Q')
    return f.read(n).decode('utf-8', 'replace')

def rdval(f, t):
    if t == 8: return rdstr(f)
    if t == 9:
        et = rd(f, 'I'); n = rd(f, 'Q')
        return [rdval(f, et) for _ in range(n)]
    return rd(f, SCALAR[t])

def load(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    ver = rd(f, 'I')
    nt = rd(f, 'Q'); nkv = rd(f, 'Q')
    kv = {}
    for _ in range(nkv):
        k = rdstr(f)
        t = rd(f, 'I')
        kv[k] = rdval(f, t)
    tensors = []
    for _ in range(nt):
        name = rdstr(f)
        nd = rd(f, 'I')
        dims = [rd(f, 'Q') for _ in range(nd)]
        ty = rd(f, 'I')
        off = rd(f, 'Q')
        tensors.append({'name':name,'dims':dims,'type':ty,'offset':off})
    align = kv.get('general.alignment', 32)
    pos = f.tell()
    pos = (pos + align - 1) // align * align
    f.seek(pos)
    return f, kv, tensors, pos, ver

if __name__ == '__main__':
    path = sys.argv[1]
    f, kv, tensors, dataoff, ver = load(path)
    print('version', ver, 'tensors', len(tensors), 'kv', len(kv), 'dataoff', dataoff)
    for k in sorted(kv):
        if k.startswith('comfy') and len(kv) > 200: continue
        v = kv[k]
        s = str(v)
        print(' ', k, '=', s[:120])
