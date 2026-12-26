"""err.py BACKEND_SO LIBDIR OUT.json [ordinary]: result (for the error against length) of ggml's attention through the engine's own libraries (ctypes, no model), shapes of the image and video models.
ordinary = the way without flash attention (scores, softmax, sum), cut into pieces of 2^29 scores as the engine does. FA_SCALE=n divides tokens and heads for a dry run."""
import array, ctypes as C, hashlib, json, os, random, statistics, struct, sys, time
so, d, out = sys.argv[1:4]; ORD = "ordinary" in sys.argv[4:]; SC = int(os.environ.get("FA_SCALE", "1")); REPS = int(os.environ.get("FA_REPS", "5")); P, Z, I, L, F = C.c_void_p, C.c_size_t, C.c_int, C.c_int64, C.c_float
base = C.CDLL(f"{d}/libggml-base.so.0", mode = C.RTLD_GLOBAL); g = C.CDLL(f"{d}/libggml.so.0", mode = C.RTLD_GLOBAL)
def fn(l, n, r, *a): f = getattr(l, n); f.restype = r; f.argtypes = list(a); return f
class IP(C.Structure): _fields_ = [("mem_size", Z), ("mem_buffer", P), ("no_alloc", C.c_bool)]
init, free, ng, fe = fn(base, "ggml_init", P, IP), fn(base, "ggml_free", None, P), fn(base, "ggml_new_graph", P, P), fn(base, "ggml_build_forward_expand", None, P, P)
t3, mm = fn(base, "ggml_new_tensor_3d", P, P, I, L, L, L), fn(base, "ggml_mul_mat", P, P, P, P); cont, tr = fn(base, "ggml_cont", P, P, P), fn(base, "ggml_transpose", P, P, P); sm, sca = fn(base, "ggml_soft_max", P, P, P), fn(base, "ggml_scale", P, P, P, F)
fa, prec = fn(base, "ggml_flash_attn_ext", P, P, P, P, P, P, F, F, F), fn(base, "ggml_flash_attn_ext_set_prec", None, P, I)
nb, al, bf = fn(base, "ggml_nbytes", Z, P), fn(base, "ggml_backend_alloc_ctx_tensors", P, P, P), fn(base, "ggml_backend_buffer_free", None, P)
st, gt, gc = fn(base, "ggml_backend_tensor_set", None, P, P, Z, Z), fn(base, "ggml_backend_tensor_get", None, P, P, Z, Z), fn(base, "ggml_backend_graph_compute", I, P, P)
reg = fn(g, "ggml_backend_load", P, C.c_char_p)(so.encode()); assert reg, "backend did not load"
dev = fn(base, "ggml_backend_reg_dev_get", P, P, Z)(reg, 0); be = fn(base, "ggml_backend_dev_init", P, P, C.c_char_p)(dev, None); assert be; name = fn(base, "ggml_backend_dev_description", C.c_char_p, P)(dev).decode()
# name: (head size, heads, rows, keys, rows of the whole model call). H3 runs 2,048 of its 19,315 rows: every row costs the same
SHAPES = {"probe64": (64, 4, 512, 512, 512), "probe128": (128, 4, 1024, 1024, 1024), "klein": (128, 24, 4608, 4608, 4608), "zimage": (128, 30, 4300, 4300, 4300), "edit": (128, 24, 8704, 8704, 8704), "h3video": (128, 56, 2048, 19315, 19315)}
random.seed(5); val = list(struct.unpack("<65521e", struct.pack("<65521e", *(random.gauss(0, 1) for _ in range(65521))))); B32, B16 = struct.pack(f"<{len(val)}f", *val), struct.pack(f"<{len(val)}e", *val)
def fill(t, b, off):
    n, o = nb(t), 0; w = 4 if b is B32 else 2; b = b[off * w:] + b[:off * w]; b = b * max(1, (4 << 20) // len(b))
    while o < n: k = min(n - o, len(b)); st(t, b, o, k); o += k
R = {"device": name, "ordinary": ORD, "ms": {}, "tflops": {}, "sha": {}}
def case(h, heads, nq, kv, same = False):   # same: the sum of flash and ordinary gets equal values
    c = init(IP(1 << 20, None, True)); q = t3(c, 0, h, nq, heads)
    if ORD: k, v = t3(c, 0, h, kv, heads), t3(c, 0, *((h, kv) if same else (kv, h)), heads); y = mm(c, cont(c, tr(c, v)) if same else v, sm(c, sca(c, mm(c, k, q), h ** -0.5)))
    else: k, v = t3(c, 1, h, kv, heads), t3(c, 1, h, kv, heads); y = fa(c, q, k, v, None, h ** -0.5, 0.0, 0.0); prec(y, 10)
    gr = ng(c); fe(gr, y); buf = al(c, be); assert buf, "no memory"; b = B32 if ORD else B16; fill(q, B32, 0); fill(k, b, 17); fill(v, b, 911); return c, gr, y, buf
R = {"device": name, "ordinary": ORD, "sha": {}}
for kv in [int(x) for x in os.environ.get("ERR_KV", "1536,6144,24576").split(",")]:
    h, H, n = 128, 8, 1024; c, gr, y, buf = case(h, H, n, kv, True); assert gc(be, gr) == 0; o = C.create_string_buffer(nb(y)); gt(y, C.addressof(o), 0, nb(y)); x = array.array("f", o.raw); bf(buf); free(c)
    if ORD: x = array.array("f", (v for r in range(n) for a in range(H) for v in x[(a * n + r) * h:(a * n + r + 1) * h]))   # heads x rows x 128 -> rows x heads x 128
    open(f"{out[:-5]}.{kv}.bin", "wb").write(x.tobytes()); R["sha"][kv] = hashlib.sha256(x.tobytes()).hexdigest()[:12]
json.dump(R, open(out, "w")); print(json.dumps(R), flush = True)
