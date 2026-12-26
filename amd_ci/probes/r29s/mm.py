"""mm.py BACKEND_SO LIBDIR OUT.json [tokens]: time of ggml's matmul per weight type, through the engine's own libraries (ctypes), shapes of the video DiT."""
import ctypes as C, json, os, sys, time, statistics
so, d, out = sys.argv[1:4]; T = int(sys.argv[4]) if len(sys.argv) > 4 else 8192; SCALE = int(os.environ.get("MM_SCALE", "1")); LIMIT = float(os.environ.get("MM_SECONDS", "100")); P, Z, I = C.c_void_p, C.c_size_t, C.c_int
base = C.CDLL(f"{d}/libggml-base.so.0", mode = C.RTLD_GLOBAL); g = C.CDLL(f"{d}/libggml.so.0", mode = C.RTLD_GLOBAL)
def fn(l, n, r, *a): f = getattr(l, n); f.restype = r; f.argtypes = list(a); return f
class IP(C.Structure): _fields_ = [("mem_size", Z), ("mem_buffer", P), ("no_alloc", C.c_bool)]
init, free = fn(base, "ggml_init", P, IP), fn(base, "ggml_free", None, P); t2 = fn(base, "ggml_new_tensor_2d", P, P, I, C.c_int64, C.c_int64); mm = fn(base, "ggml_mul_mat", P, P, P, P); ng = fn(base, "ggml_new_graph", P, P); fe = fn(base, "ggml_build_forward_expand", None, P, P)
nb = fn(base, "ggml_nbytes", Z, P); al = fn(base, "ggml_backend_alloc_ctx_tensors", P, P, P); bf = fn(base, "ggml_backend_buffer_free", None, P); st = fn(base, "ggml_backend_tensor_set", None, P, P, Z, Z); gc = fn(base, "ggml_backend_graph_compute", I, P, P)
reg = fn(g, "ggml_backend_load", P, C.c_char_p)(so.encode()); assert reg, "backend did not load"
dev = fn(base, "ggml_backend_reg_dev_get", P, P, Z)(reg, 0); be = fn(base, "ggml_backend_dev_init", P, P, C.c_char_p)(dev, None); assert be; name = fn(base, "ggml_backend_dev_description", C.c_char_p, P)(dev).decode()
TYPES = {"Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "Q8_0": 8, "F16": 1}; SHAPES = {"qkv": (5376, 21504), "out": (7168, 5376), "fc1": (5376, 28672), "fc2": (14336, 5376)}; R = {"device": name, "tokens": T, "ms": {}}; t0 = time.time(); junk = os.urandom(8 << 20)
def fill(t, small):
    n = nb(t); o = 0; b = (b"\x00\x3c" * (4 << 20)) if small else junk
    while o < n: k = min(n - o, len(b)); st(t, b, o, k); o += k
for turn in range(2):
    for ty, code in (list(TYPES.items()) if turn == 0 else list(TYPES.items())[::-1]):
        for sh, (a, b) in SHAPES.items():
            if time.time() - t0 > LIMIT: R["cut"] = True; continue
            a, b = a // SCALE // 256 * 256, b // SCALE; c = init(IP(1 << 20, None, True)); w, x = t2(c, code, a, b), t2(c, 0, a, T // SCALE); y = mm(c, w, x); gr = ng(c); fe(gr, y); buf = al(c, be); assert buf, (ty, sh); fill(w, False); fill(x, True)
            for i in range(int(os.environ.get('MM_REPS','7'))):
                s = time.perf_counter(); rc = gc(be, gr); e = (time.perf_counter() - s) * 1000; assert rc == 0
                if i: R["ms"].setdefault(ty, {}).setdefault(sh, []).append(round(e, 2))   # the first one builds the pipeline
            bf(buf); free(c)
R["block_ms"] = {ty: round(sum(statistics.median(v) for v in s.values()), 1) for ty, s in R["ms"].items() if len(s) == 4}; R["s"] = round(time.time() - t0, 1)
m = R["ms"]; md = lambda t, s: statistics.median(m[t][s])
try: R["block_file_ms"] = {"UD-Q3_K_XL": round(md("Q5_K", "qkv") + md("Q5_K", "out") + md("Q2_K", "fc1") + md("Q2_K", "fc2"), 1), "Q4_K": R["block_ms"]["Q4_K"]}
except KeyError: pass
R["min_ms"] = {ty: round(sum(min(v) for v in s.values()), 1) for ty, s in R["ms"].items() if len(s) == 4}
# the same real weights in every arm: hash of the product, for the three tile sizes
import array, hashlib, random
random.seed(7); src = array.array("f", (random.gauss(0, 0.05) for _ in range(1024 * 640))); act = array.array("f", (random.gauss(0.2, 1) for _ in range(1024 * 640))); qc = fn(base, "ggml_quantize_chunk", Z, I, P, P, C.c_int64, C.c_int64, C.c_int64, P); tg = fn(base, "ggml_backend_tensor_get", None, P, P, Z, Z); R["sha"] = {}; R["head"] = {}
for ty, code in TYPES.items():
    if ty == "F16": continue
    for a, b, t in ((1024, 640, 640), (512, 48, 40), (256, 24, 12)):
        c = init(IP(1 << 20, None, True)); w, x = t2(c, code, a, b), t2(c, 0, a, t); y = mm(c, w, x); gr = ng(c); fe(gr, y); buf = al(c, be); q = C.create_string_buffer(nb(w)); p = src.buffer_info()[0]
        assert qc(code, p, C.addressof(q), 0, b, a, None) == nb(w); st(w, C.addressof(q), 0, nb(w)); st(x, act.buffer_info()[0], 0, a * t * 4); assert gc(be, gr) == 0
        o = C.create_string_buffer(nb(y)); tg(y, C.addressof(o), 0, nb(y)); R["sha"][f"{ty}:{a}x{b}x{t}"] = hashlib.sha256(o.raw).hexdigest()[:12]; v = array.array("f"); v.frombytes(o.raw[:16]); R["head"][f"{ty}:{a}"] = [round(z, 5) for z in v]
        if a == 1024: open(out[:-5] + f".{ty}.bin", "wb").write(o.raw)
        bf(buf); free(c)
json.dump(R, open(out, "w"), indent = 1); print(json.dumps(R), flush = True)
