#!/usr/bin/env python3
"""fa_probe.py LIBDIR [--dev ROCm0] [--out x.json]: is ggml_flash_attn_ext causal? Stdlib + ctypes on any ggml shared build.
For each shape: run the op with a causal mask, change the query / key / value of token t only, and compare the rows before t bit by bit.
Also a repeat (A/A), a sensitivity count (row t must change) and the per-row NMSE against the CPU backend."""
import argparse, array, ctypes as C, glob, json, math, os, random, struct, sys

ap = argparse.ArgumentParser()
ap.add_argument("libdir"); ap.add_argument("--dev", default="ROCm0"); ap.add_argument("--out"); ap.add_argument("--tag", default="")
ap.add_argument("--heads", default="256,128,64"); ap.add_argument("--rows", default="4,8,9,10,11,12,14,16,24,32,64"); ap.add_argument("--full", action="store_true")
ap.add_argument("--scales", default="1,3")
a = ap.parse_args()
D = os.path.abspath(a.libdir); WIN = os.name == "nt"
if WIN:
    os.add_dll_directory(D); os.environ["PATH"] = D + os.pathsep + os.environ["PATH"]
def lib(n):
    for p in ((n + ".dll",) if WIN else ("lib%s.so" % n,)):
        f = os.path.join(D, p)
        if os.path.exists(f):
            return C.CDLL(f, mode=getattr(C, "RTLD_GLOBAL", 0)) if not WIN else C.CDLL(f)
    raise SystemExit("missing " + n)
B = lib("ggml-base"); G = lib("ggml")
P, I, I64, SZ, F = C.c_void_p, C.c_int, C.c_int64, C.c_size_t, C.c_float
class InitP(C.Structure):
    _fields_ = [("mem_size", SZ), ("mem_buffer", P), ("no_alloc", C.c_bool)]
def fn(L, name, res, *args):
    f = getattr(L, name); f.restype = res; f.argtypes = list(args); return f
load = fn(G, "ggml_backend_load_all_from_path", None, C.c_char_p)
dev_by_name = fn(G, "ggml_backend_dev_by_name", P, C.c_char_p)
init_best = fn(G, "ggml_backend_init_by_type", P, I, C.c_char_p)
dev_init = fn(B, "ggml_backend_dev_init", P, P, C.c_char_p)
ginit = fn(B, "ggml_init", P, InitP); gfree = fn(B, "ggml_free", None, P)
new4 = fn(B, "ggml_new_tensor_4d", P, P, I, I64, I64, I64, I64)
fa = fn(B, "ggml_flash_attn_ext", P, P, P, P, P, P, F, F, F)
newg = fn(B, "ggml_new_graph", P, P); expand = fn(B, "ggml_build_forward_expand", None, P, P)
alloc = fn(B, "ggml_backend_alloc_ctx_tensors", P, P, P); bfree = fn(B, "ggml_backend_buffer_free", None, P)
comp = fn(B, "ggml_backend_graph_compute", I, P, P)
tset = fn(B, "ggml_backend_tensor_set", None, P, P, SZ, SZ); tget = fn(B, "ggml_backend_tensor_get", None, P, P, SZ, SZ)
load(D.encode())
dev = dev_by_name(a.dev.encode())
if not dev:
    raise SystemExit("no device " + a.dev)
gpu = dev_init(dev, None); cpu = init_best(0, None)
F32, F16 = 0, 1
def f16(v):
    return struct.pack("<%de" % len(v), *v)

class Op:
    def __init__(s, be, d, nh, nkv, kv, n):
        s.be = be; s.ctx = ginit(InitP(1 << 20, None, True)); c = s.ctx
        s.q = new4(c, F32, d, n, nh, 1); s.k = new4(c, F16, d, kv, nkv, 1); s.v = new4(c, F16, d, kv, nkv, 1); s.m = new4(c, F16, kv, n, 1, 1)
        s.o = fa(c, s.q, s.k, s.v, s.m, 1.0 / math.sqrt(d), 0.0, 0.0)
        s.g = newg(c); expand(s.g, s.o); s.buf = alloc(c, be); s.nout = d * nh * n * 4
    def run(s):
        r = comp(s.be, s.g)
        assert r == 0, "compute status %d" % r
        b = C.create_string_buffer(s.nout); tget(s.o, b, 0, s.nout); return b.raw
    def close(s):
        bfree(s.buf); gfree(s.ctx)

def gauss(rng, n, sc):
    return [rng.gauss(0.0, sc) for _ in range(n)]

res = []
for d in [int(x) for x in a.heads.split(",")]:
    for nh, nkv in ((24, 4), (16, 2), (16, 8), (16, 4), (8, 2)):
        for sc in [float(x) for x in a.scales.split(",")]:
            for n in [int(x) for x in a.rows.split(",")]:
                past, kv = 100, 256
                rng = random.Random(n * 1000 + d + nh)
                Q = [gauss(rng, d, sc) for _ in range(nh * n)]; K = [gauss(rng, d, 1.0) for _ in range(nkv * (past + n))]; V = [gauss(rng, d, 1.0) for _ in range(nkv * (past + n))]
                ops = [Op(gpu, d, nh, nkv, kv, n), Op(cpu, d, nh, nkv, kv, n)]
                mask = array.array("H")
                for r in range(n):
                    mask.extend([0] * (past + r + 1) + [0xFC00] * (kv - past - r - 1))
                mb = mask.tobytes()
                def put(op, t, base, h, row, vals, half, rows):
                    b = f16(vals) if half else struct.pack("<%df" % len(vals), *vals)
                    tset(t, b, (h * rows + row) * len(b), len(b))
                zero = b"\0" * (d * 2 * kv * nkv)
                for op in ops:
                    tset(op.m, mb, 0, len(mb)); tset(op.k, zero, 0, len(zero)); tset(op.v, zero, 0, len(zero))
                    for h in range(nh):
                        for r in range(n): put(op, op.q, 0, h, r, Q[h * n + r], False, n)
                    for h in range(nkv):
                        for r in range(past + n):
                            put(op, op.k, 0, h, r, K[h * (past + n) + r], True, kv); put(op, op.v, 0, h, r, V[h * (past + n) + r], True, kv)
                g, c = ops
                b0 = g.run(); aa = b0 == g.run(); ref = c.run(); rb = d * nh * 4
                x = array.array("f", b0); y = array.array("f", ref); nm = []
                for r in range(n):
                    s0, s1 = r * d * nh, (r + 1) * d * nh
                    e = sum((x[i] - y[i]) ** 2 for i in range(s0, s1)); z = sum(y[i] ** 2 for i in range(s0, s1)); nm.append(e / z if z else e)
                leaks = {}; insens = 0; mx = 0.0
                for what in ("q", "k", "v"):
                    for t in range(1, n):
                        r2 = random.Random(t * 7 + 5)
                        def setrow(new):
                            if what == "q":
                                for h in range(nh): put(g, g.q, 0, h, t, gauss(r2, d, sc) if new else Q[h * n + t], False, n)
                            else:
                                T, S = (g.k, K) if what == "k" else (g.v, V)
                                for h in range(nkv): put(g, T, 0, h, past + t, gauss(r2, d, 1.0) if new else S[h * (past + n) + past + t], True, kv)
                        setrow(True); b1 = g.run(); setrow(False)
                        bad = [r for r in range(t) if b1[r * rb:(r + 1) * rb] != b0[r * rb:(r + 1) * rb]]
                        if b1[t * rb:(t + 1) * rb] == b0[t * rb:(t + 1) * rb]: insens += 1
                        if bad:
                            z = array.array("f", b1); m = max(abs(z[i] - x[i]) for r in bad for i in range(r * d * nh, (r + 1) * d * nh)); mx = max(mx, m)
                            leaks.setdefault(what, []).append([t, bad, m])
                rec = dict(tag=a.tag, head=d, nh=nh, nkv=nkv, gqa=nh // nkv, qscale=sc, n=n, aa_same=aa, max_row_nmse=max(nm), worst_row=nm.index(max(nm)), leaks=leaks, n_leaks=sum(len(v) for v in leaks.values()), max_abs=mx, insensitive=insens)
                res.append(rec)
                print("%s head %d gqa %d qs %g n %2d: aa %s nmse %.1e (row %d) leaks q/k/v %s max %.3g insens %d %s" % (a.tag, d, nh // nkv, sc, n, aa, rec["max_row_nmse"], rec["worst_row"],
                      "/".join(str(len(leaks.get(w, []))) for w in "qkv"), mx, insens, json.dumps({w: [l[:2] for l in v[:4]] for w, v in leaks.items()}) if leaks else ""), flush=True)
                for op in ops: op.close()
print("FA_PROBE %s shapes %d leaking %d aa_bad %d insensitive %d max_nmse %.2e" % (a.tag, len(res), sum(r["n_leaks"] > 0 for r in res), sum(not r["aa_same"] for r in res), sum(r["insensitive"] for r in res), max(r["max_row_nmse"] for r in res)))
if a.out: json.dump(res, open(a.out, "w"))
