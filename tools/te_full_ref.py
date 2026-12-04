import numpy as np, struct, math, sys
GG = sys.argv[1] if len(sys.argv) > 1 else 'E:/sdvkmodel/models/hassaku-xl/hassakuXLSfwNsfw_betaV06-Lightning.q8_0.gguf'
CTX = sys.argv[2] if len(sys.argv) > 2 else 'build/infervk_ctx_cond.f32'
N, D, H, HD = 77, 768, 12, 64
LAYERS = 12
IDS = [49406, 320, 1125, 539, 320, 2368, 49407]

def parse(gg):
    f = open(gg, 'rb'); f.read(8)
    nt, nk = struct.unpack('<Q', f.read(8))[0], struct.unpack('<Q', f.read(8))[0]
    for _ in range(nk):
        n = struct.unpack('<Q', f.read(8))[0]; f.read(n)
        t = struct.unpack('<I', f.read(4))[0]
        f.read(16 if t == 8 else (4 if t in (0, 4, 5, 6, 7) else 8))
    ts = {}
    for _ in range(nt):
        n = struct.unpack('<Q', f.read(8))[0]; name = f.read(n).decode()
        nd = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        ty = struct.unpack('<I', f.read(4))[0]; off = struct.unpack('<Q', f.read(8))[0]
        ts[name] = (dims, ty, off)
    return f, ts, (f.tell() + 31) // 32 * 32

f, ts, data = parse(GG)
PRE = 'cond_stage_model.transformer.text_model.'
def w(nm):
    dims, ty, off = ts[PRE + nm]
    n = 1
    for d in dims: n *= d
    f.seek(data + off)
    assert ty == 8, (nm, ty)
    out = []
    for _ in range(n // 32):
        sc = struct.unpack('<e', f.read(2))[0]
        qs = struct.unpack('<32b', f.read(32))
        out.extend([c * sc for c in qs])
    return np.array(out, dtype=np.float64).reshape(dims[::-1])

def ln(x, p, eps=1e-5):
    m = x.mean(1, keepdims=True); v = x.var(1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w(p + '.weight') + w(p + '.bias')

def gelu(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))

mask = np.triu(np.ones((N, N), bool), 1)
def attn(h, lp):
    q = h @ w(lp + 'self_attn.q_proj.weight').T + w(lp + 'self_attn.q_proj.bias')
    k = h @ w(lp + 'self_attn.k_proj.weight').T + w(lp + 'self_attn.k_proj.bias')
    v = h @ w(lp + 'self_attn.v_proj.weight').T + w(lp + 'self_attn.v_proj.bias')
    a = q.reshape(N, H, HD).transpose(1, 0, 2)
    b = k.reshape(N, H, HD).transpose(1, 0, 2)
    c = v.reshape(N, H, HD).transpose(1, 0, 2)
    S = np.einsum('hqd,hkd->hqk', a / math.sqrt(HD), b)
    S = np.where(mask, -1e30, S)
    S = S - S.max(2, keepdims=True)
    P = np.exp(S); P /= P.sum(2, keepdims=True)
    o = np.einsum('hqk,hkd->hqd', P, c).transpose(1, 0, 2).reshape(N, D)
    return o @ w(lp + 'self_attn.out_proj.weight').T + w(lp + 'self_attn.out_proj.bias')

ids = [IDS[i] if i < len(IDS) else 49407 for i in range(N)]
tok = w('embeddings.token_embedding.weight')[ids]
x = tok + w('embeddings.position_embedding.weight')
for l in range(LAYERS):
    lp = 'encoder.layers.%d.' % l
    x = x + attn(ln(x, lp + 'layer_norm1'), lp)
    x = x + gelu(ln(x, lp + 'layer_norm2') @ w(lp + 'mlp.fc1.weight').T + w(lp + 'mlp.fc1.bias')) @ w(lp + 'mlp.fc2.weight').T + w(lp + 'mlp.fc2.bias')
f_ = ln(x, 'final_layer_norm')
np.save('tools/tmp/ref_clip_l.npy', f_.astype(np.float32))

eng = np.frombuffer(open(CTX, 'rb').read(), dtype=np.float32).astype(np.float64).reshape(N, 2048)
cl = eng[:, :768]; cg = eng[:, 768:]
print('ref  rms %.5f' % math.sqrt((f_ ** 2).mean()))
print('engL rms %.5f' % math.sqrt((cl ** 2).mean()))
print('CLIP-L corr %.6f  maxabs %.5f' % (np.corrcoef(f_.ravel(), cl.ravel())[0, 1], np.abs(f_ - cl).max()))
