import struct, sys, argparse, math, random

def byte_table():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: c for b, c in zip(bs, cs)}

def cp_to_utf8(cp):
    if cp < 0x80: return bytes([cp])
    if cp < 0x800: return bytes([0xC0 | (cp >> 6), 0x80 | (cp & 0x3F)])
    return bytes([0xE0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3F), 0x80 | (cp & 0x3F)])

def wstr(f, s):
    b = s.encode('utf-8')
    f.write(struct.pack('<Q', len(b)))
    f.write(b)

def kv_str(f, k, v):
    wstr(f, k); f.write(struct.pack('<I', 8)); wstr(f, v)

def kv_u32(f, k, v):
    wstr(f, k); f.write(struct.pack('<I', 4)); f.write(struct.pack('<I', v))

def kv_f32(f, k, v):
    wstr(f, k); f.write(struct.pack('<I', 6)); f.write(struct.pack('<f', v))

def kv_strs(f, k, arr):
    wstr(f, k); f.write(struct.pack('<I', 9)); f.write(struct.pack('<I', 8)); f.write(struct.pack('<Q', len(arr)))
    for s in arr: wstr(f, s)

def q8_0(vals):
    out = bytearray()
    for i in range(0, len(vals), 32):
        blk = vals[i:i+32]
        amax = max(abs(v) for v in blk) or 1e-8
        d = amax / 127.0
        out += struct.pack('<e', d)
        for v in blk:
            q = int(round(v / d))
            q = max(-128, min(127, q))
            out += struct.pack('<b', q)
    return bytes(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--layers', type=int, default=2)
    ap.add_argument('--dim', type=int, default=64)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--kv-heads', type=int, default=2)
    ap.add_argument('--hd', type=int, default=16)
    ap.add_argument('--ffn', type=int, default=128)
    ap.add_argument('--vocab', type=int, default=256)
    ap.add_argument('--ctx', type=int, default=128)
    ap.add_argument('--experts', type=int, default=0)
    ap.add_argument('--topk', type=int, default=0)
    ap.add_argument('--ffnexp', type=int, default=0)
    ap.add_argument('--shared', type=int, default=0)
    ap.add_argument('--q8', action='store_true')
    ap.add_argument('--theta', type=float, default=10000.0)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    random.seed(a.seed)

    arch = 'qwen2moe' if a.experts else 'llama'
    dim, ffn = a.dim, a.ffn
    n_exp = a.experts
    ffn_exp = a.ffnexp or a.ffn
    kv_dim = a.kv_heads * a.hd
    table = byte_table()
    toks = [cp_to_utf8(table[b]).decode('utf-8') for b in range(256)]
    toks += ['<|im_start|>', '<|im_end|>', '<|endoftext|>']
    merges = ['h e', 'l l', 'Ġ t', 'a n']
    vocab = len(toks)

    tensors = []

    def add(name, dims, shape_rows, scale=0.02, ones=False):
        n = 1
        for d in dims: n *= d
        vals = [1.0] * n if ones else [random.gauss(0, scale) for _ in range(n)]
        tensors.append((name, dims, vals))

    add('token_embd.weight', [dim, vocab], vocab)
    add('output_norm.weight', [dim], 1, ones=True)
    add('output.weight', [dim, vocab], vocab)
    for i in range(a.layers):
        p = f'blk.{i}.'
        add(p + 'attn_norm.weight', [dim], 1, ones=True)
        add(p + 'ffn_norm.weight', [dim], 1, ones=True)
        add(p + 'attn_q.weight', [dim, a.heads * a.hd], a.heads * a.hd)
        add(p + 'attn_k.weight', [dim, kv_dim], kv_dim)
        add(p + 'attn_v.weight', [dim, kv_dim], kv_dim)
        add(p + 'attn_output.weight', [dim, dim], dim)
        if n_exp:
            add(p + 'ffn_gate_inp.weight', [dim, n_exp], n_exp, scale=0.1)
            add(p + 'ffn_gate_exps.weight', [dim, ffn_exp, n_exp], ffn_exp * n_exp)
            add(p + 'ffn_up_exps.weight', [dim, ffn_exp, n_exp], ffn_exp * n_exp)
            add(p + 'ffn_down_exps.weight', [ffn_exp, dim, n_exp], dim * n_exp)
            if a.shared:
                add(p + 'ffn_gate_shexp.weight', [dim, ffn_exp], ffn_exp)
                add(p + 'ffn_up_shexp.weight', [dim, ffn_exp], ffn_exp)
                add(p + 'ffn_down_shexp.weight', [ffn_exp, dim], dim)
        else:
            add(p + 'ffn_gate.weight', [dim, ffn], ffn)
            add(p + 'ffn_up.weight', [dim, ffn], ffn)
            add(p + 'ffn_down.weight', [ffn, dim], dim)

    blobs = []
    for name, dims, vals in tensors:
        if a.q8 and len(dims) >= 2 and dims[0] % 32 == 0:
            blobs.append((name, dims, 8, q8_0(vals)))
        else:
            blobs.append((name, dims, 0, struct.pack('<%df' % len(vals), *vals)))

    import io
    kvbuf = io.BytesIO()
    nkv = 0
    def K(fn, *args):
        nonlocal nkv
        fn(kvbuf, *args)
        nkv += 1
    K(kv_str, 'general.architecture', arch)
    K(kv_str, 'general.name', 'tiny-' + ('moe' if n_exp else 'dense'))
    K(kv_u32, arch + '.block_count', a.layers)
    K(kv_u32, arch + '.embedding_length', dim)
    K(kv_u32, arch + '.feed_forward_length', ffn)
    K(kv_u32, arch + '.attention.head_count', a.heads)
    K(kv_u32, arch + '.attention.head_count_kv', a.kv_heads)
    K(kv_u32, arch + '.attention.key_length', a.hd)
    K(kv_u32, arch + '.attention.value_length', a.hd)
    K(kv_f32, arch + '.attention.layer_norm_rms_epsilon', 1e-6)
    K(kv_f32, arch + '.rope.freq_base', a.theta)
    K(kv_u32, arch + '.context_length', a.ctx)
    if n_exp:
        K(kv_u32, arch + '.expert_count', n_exp)
        K(kv_u32, arch + '.expert_used_count', a.topk or 2)
        K(kv_u32, arch + '.expert_feed_forward_length', ffn_exp)
        if a.shared:
            K(kv_u32, arch + '.expert_shared_count', 1)
            K(kv_u32, arch + '.expert_shared_feed_forward_length', ffn_exp)
    K(kv_str, 'tokenizer.ggml.model', 'gpt2')
    K(kv_strs, 'tokenizer.ggml.tokens', toks)
    K(kv_strs, 'tokenizer.ggml.merges', merges)
    K(kv_u32, 'tokenizer.ggml.eos_token_id', vocab - 1)
    K(kv_u32, 'tokenizer.ggml.bos_token_id', vocab - 2)

    f = io.BytesIO()
    f.write(b'GGUF')
    f.write(struct.pack('<I', 3))
    f.write(struct.pack('<Q', len(blobs)))
    f.write(struct.pack('<Q', nkv))
    f.write(kvbuf.getvalue())
    data_start = f.tell()
    off = 0
    infos = []
    for name, dims, ty, data in blobs:
        infos.append((name, dims, ty, off, len(data)))
        off = (off + len(data) + 31) // 32 * 32
    for name, dims, ty, o, n in infos:
        wstr(f, name)
        f.write(struct.pack('<I', len(dims)))
        for d in dims: f.write(struct.pack('<Q', d))
        f.write(struct.pack('<I', ty))
        f.write(struct.pack('<Q', o))
    cur = f.tell()
    pad = (32 - (cur % 32)) % 32
    f.write(b'\x00' * pad)
    base = f.tell()
    for name, dims, ty, o, n in infos:
        assert f.tell() - base == o, (name, f.tell() - base, o)
        data = dict((b[0], b[3]) for b in blobs)[name]
        f.write(data)
        pad = (32 - (f.tell() % 32)) % 32
        f.write(b'\x00' * pad)
    open(a.out, 'wb').write(f.getvalue())
    total = sum(len(b[3]) for b in blobs)
    print(f'wrote {a.out}: {len(blobs)} tensors, vocab {vocab}, {total/1048576:.2f} MB')

if __name__ == '__main__':
    main()
