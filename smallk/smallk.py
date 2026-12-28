#!/usr/bin/env python3
# smallk.py LIBDIR [reps] : MUL_MAT with a tiny inner size (k x m against k x n) on the first GPU of the ggml libraries in LIBDIR, against numpy.
import ctypes as C, glob, json, os, sys
import numpy as np
D = os.path.abspath(sys.argv[1]); REP = int(sys.argv[2]) if len(sys.argv) > 2 else 3; W = os.name == "nt"
def lib(n):
    f = [os.path.join(D, n + ".dll")] if W else sorted(glob.glob(os.path.join(D, "lib%s.so*" % n)))
    return C.CDLL(f[0], mode=C.RTLD_GLOBAL)
if W: os.add_dll_directory(D); os.environ["PATH"] = D + os.pathsep + os.environ["PATH"]
B = lib("ggml-base"); G = lib("ggml"); P, I, Z = C.c_void_p, C.c_int, C.c_size_t
class IP(C.Structure): _fields_ = [("size", Z), ("buf", P), ("no_alloc", C.c_bool)]
def f(l, n, r, *a): x = getattr(l, n); x.restype = r; x.argtypes = a; return x
init = f(B, "ggml_init", P, IP); free = f(B, "ggml_free", None, P); t2 = f(B, "ggml_new_tensor_2d", P, P, I, C.c_int64, C.c_int64); mm = f(B, "ggml_mul_mat", P, P, P, P); vw = f(B, "ggml_view_2d", P, P, P, C.c_int64, C.c_int64, Z, Z)
ng = f(B, "ggml_new_graph", P, P); ex = f(B, "ggml_build_forward_expand", None, P, P); al = f(B, "ggml_backend_alloc_ctx_tensors", P, P, P); bf = f(B, "ggml_backend_buffer_free", None, P)
st = f(B, "ggml_backend_tensor_set", None, P, P, Z, Z); gt = f(B, "ggml_backend_tensor_get", None, P, P, Z, Z); gc = f(B, "ggml_backend_graph_compute", I, P, P); dn = f(B, "ggml_backend_dev_name", C.c_char_p, P); dd = f(B, "ggml_backend_dev_description", C.c_char_p, P); di = f(B, "ggml_backend_dev_init", P, P, P)
f(G, "ggml_backend_load_all_from_path", None, C.c_char_p)(D.encode()); cnt = f(G, "ggml_backend_dev_count", Z)(); get = f(G, "ggml_backend_dev_get", P, Z)
CPU = os.environ.get("DEV") == "CPU"; dev = [get(i) for i in range(cnt) if (dn(get(i)) == b"CPU" if CPU else b"ROCm" in dn(get(i)) or b"HIP" in dn(get(i)))]
if not dev: sys.exit("NO ROCm DEVICE: %s" % [dn(get(i)) for i in range(cnt)])
print("DEVICE", dn(dev[0]).decode(), dd(dev[0]).decode(), "libs", D, flush=True); be = di(dev[0], None); R = np.random.default_rng(int(os.environ.get("SEED") or 7))
if CPU:   # as many threads as test-backend-ops takes: all
    f(B, "ggml_backend_dev_backend_reg", P, P); sn = f(B, "ggml_backend_reg_get_proc_address", P, P, C.c_char_p)(B.ggml_backend_dev_backend_reg(dev[0]), b"ggml_backend_set_n_threads"); NT = int(os.environ.get("THREADS") or os.cpu_count()); C.CFUNCTYPE(None, P, I)(sn)(be, NT); print("CPU threads", NT)
def run(ty, k, m, n, rep):
    c = init(IP(1 << 20, None, True)); a = t2(c, 1 if ty == "f16" else 0, k, m); b = t2(c, 0, k, n); d = mm(c, a, b); g = ng(c); ex(g, d); buf = al(c, be); x = R.uniform(-1, 1, (m, k)).astype(ty.replace("f", "float")); y = R.uniform(-1, 1, (n, k)).astype("float32"); o = np.full((n, m), 9e9, "float32")
    st(a, x.ctypes.data, 0, x.nbytes); st(b, y.ctypes.data, 0, y.nbytes); rc = gc(be, g); gt(d, o.ctypes.data, 0, o.nbytes); bk = np.empty_like(y); gt(b, bk.ctypes.data, 0, bk.nbytes); w = (y.astype("float64") @ x.astype("float64").T); bf(buf); free(c)
    e = np.abs(o - w) > 1e-4; r = dict(type=ty, k=k, m=m, n=n, rep=rep, rc=rc, wrong=int(e.sum()), nmse=float(((o - w) ** 2).sum() / (w ** 2).sum()))
    if e.any(): i = np.argwhere(e); r.update(columns=sorted(set(map(int, i[:, 0])))[:12], n_columns=len(set(map(int, i[:, 0]))), last_column=int(i[:, 0].max()), rows=sorted(set(map(int, i[:, 1]))), got=[float(o[tuple(q)]) for q in i[:6]], want=[float(w[tuple(q)]) for q in i[:6]], x=x.ravel()[:16].tolist(), y=[float(y[q[0], 0]) for q in i[:6]], input_back_same=bool((bk == y).all()))
    return r
bad = tot = 0; S = {}
if os.environ.get("ORDER") == "ops":   # the first products of test-backend-ops -o MUL_MAT in its order, as the first work of the process
    for k in (1, 2):
        for m in (1, 3, 16):
            for n in (1, 7, 3072):
                r = run("f32", k, m, n, 0); tot += 1; bad += bool(r["wrong"])
                if r["wrong"]: print("WRONG", json.dumps(r), flush=True)
    print("SMALLK wrong %d of %d products" % (bad, tot)); sys.exit(0)
if (os.environ.get("ORDER") or "").startswith("pos"):   # pos3: the product f32 m=3 n=3072 k=1 as the third of the process, small ones before it, then once more
    q = int(os.environ["ORDER"][3:]); L = [run("f32", 1, 1 + i % 3, 7, 0) for i in range(q - 1)] + [run("f32", 1, 3, 3072, 0), run("f32", 1, 3, 3072, 1)]; w = [r for r in L if r["wrong"]]
    for r in w: print("WRONG", json.dumps(r), flush=True)
    print("POS", q, "wrong", [i + 1 for i, r in enumerate(L) if r["wrong"]], "of", len(L)); sys.exit(0)
for rep in range(REP):
    for ty in ("f32", "f16"):
        for k in range(1, 9):
            for m in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16):
                for n in (1, 7, 64, 255, 256, 257, 512, 768, 1024, 1536, 2048, 2304, 2560, 2816, 3071, 3072, 3073, 4096, 6144, 3072 * 64, 100003):
                    r = run(ty, k, m, n, rep); tot += 1
                    if r["wrong"] or r["rc"]:
                        bad += 1; S.setdefault((ty, k, m, n), []).append(r["wrong"])
                        if len(S[ty, k, m, n]) == 1 and len(S) <= 60: print("WRONG", json.dumps(r), flush=True)
print("SHAPES WRONG", {"%s k%d m%d n%d" % q: v for q, v in S.items()}); print("SMALLK wrong %d of %d products" % (bad, tot))
