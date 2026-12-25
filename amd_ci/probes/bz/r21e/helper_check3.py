"""Triton's helper: the signed file of unsloth_triton_helper (arm signed) against unsloth/_triton_ctypes_helper.py (arm ctypes), each arm in its own process. Neither needs a file compiled on this PC.
  python helper_check3.py          TREES = folder with main/ and pr/ (sac3.py setup made them), folder helper/ = the unpacked wheel"""
import hashlib, json, os, statistics, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__)); TREES = os.environ.get("TREES") or HERE


def arm(name):
    import importlib.util
    import torch
    import triton
    import triton.language as tl
    import tempfile
    os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix=f"tc_{name}_")
    if sys.platform == "win32" and "CC" not in os.environ:
        tcc = os.path.join(os.path.dirname(triton.__file__), "runtime", "tcc", "tcc.exe")
        if os.path.isfile(tcc): os.environ["CC"] = tcc   # as Studio does without Visual Studio
    loaded = []
    from importlib.machinery import ExtensionFileLoader
    real = ExtensionFileLoader.create_module
    def create(self, spec):
        m = real(self, spec)
        if spec.name in ("cuda_utils", "hip_utils"): loaded.append(spec.origin)
        return m
    ExtensionFileLoader.create_module = create
    def by_path(mod, tree, file):
        spec = importlib.util.spec_from_file_location(mod, os.path.join(TREES, tree, "unsloth", file)); m = importlib.util.module_from_spec(spec); sys.modules[mod] = m; spec.loader.exec_module(m); return m
    if name == "signed":
        by_path("_unsloth_windows_refused_libraries", "main", "_windows_refused_libraries.py").install()
    else:
        assert by_path("h", "pr", "_triton_ctypes_helper.py").install("hip_utils" if torch.version.hip else "cuda_utils"), "install refused"
    from triton.runtime import driver
    out = {"arm": name, "torch": torch.__version__, "triton": triton.__version__, "card": torch.cuda.get_device_name(0)}
    out["utils_is_python"] = type(driver.active.utils.launch).__name__ == "function"
    out["loaded"] = loaded
    if name == "signed": assert not out["utils_is_python"] and loaded and all("unsloth_triton_helper" in f for f in loaded), f"not the signed file: {loaded}"
    else: assert out["utils_is_python"] and not loaded, f"a compiled helper was loaded: {loaded}"
    out["props"] = driver.active.utils.get_device_properties(0)
    HIP = bool(torch.version.hip); out["cap"] = (0, 0) if HIP else driver.active.utils.get_device_capability(0)
    H = {}

    def digest(key, *ts):
        H[key] = hashlib.sha256(b"".join(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes() for t in ts)).hexdigest()[:16]

    @triton.jit(do_not_specialize=["i8", "i16", "i32", "i64", "b", "f"])
    def scalars(o, i8, i16, i32, i64, b, f, N: tl.constexpr):
        x = tl.arange(0, N)
        tl.store(o + x, (i8.to(tl.float64) + i16.to(tl.float64) * 3 + i32.to(tl.float64) * 5 + i64.to(tl.float64) * 7 + b.to(tl.float64) * 11 + f.to(tl.float64) * 13) * (x + 1))

    o = torch.zeros(64, device="cuda", dtype=torch.float64)
    n = 0
    for vals in ((1, 2, 3, 4, True, 0.1), (-5, 300, -70000, 2**40, False, -1e30), (7, -300, 2**31 - 1, -(2**62), True, 3.3e-41), (0, 0, 2**32 - 1, 2**63 + 5, False, float("inf"))):
        scalars[(1,)](o, *vals, N=64); digest(f"scalars{n}", o); n += 1

    @triton.jit
    def nested(o, t, p, N: tl.constexpr):
        x = tl.arange(0, N)
        a, (c, d) = t
        v = tl.load(a + x) * c + d
        if p is not None:
            v += tl.load(p + x)
        tl.store(o + x, v)

    a = torch.arange(64, device="cuda", dtype=torch.float32); q = torch.zeros_like(a)
    nested[(1,)](q, (a, (2.5, 3)), None, N=64); digest("tuple_none", q)
    nested[(1,)](q, (a, (2.5, 3)), a, N=64); digest("tuple_ptr", q)
    pinned = torch.arange(64, dtype=torch.float32).pin_memory()
    nested[(1,)](q, (a, (2.5, 3)), pinned, N=64); torch.cuda.synchronize(); digest("pinned", q)
    try:
        nested[(1,)](q, (torch.zeros(64), (2.5, 3)), None, N=64); H["cpu_tensor"] = "no error"
    except Exception as e:
        H["cpu_tensor"] = type(e).__name__
    @triton.jit
    def matmul(o, a, b, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        i = tl.program_id(0) * BM + tl.arange(0, BM); j = tl.program_id(1) * BN + tl.arange(0, BN); k = tl.arange(0, BK)
        pa = a + i[:, None] * K + k[None, :]; pb = b + k[:, None] * N + j[None, :]
        acc = tl.zeros((BM, BN), tl.float32)
        for _ in range(0, K, BK):
            acc = tl.dot(tl.load(pa), tl.load(pb), acc); pa += BK; pb += BK * N
        tl.store(o + i[:, None] * N + j[None, :], acc.to(tl.float16))

    torch.manual_seed(0)
    A = torch.randn(1024, 1024, device="cuda", dtype=torch.float16); B = torch.randn_like(A); C = torch.zeros_like(A)
    mm = lambda c: matmul[(16, 16)](c, A, B, 1024, 1024, 1024, BM=64, BN=64, BK=32, num_warps=4)
    mm(C); digest("matmul", C)
    # threads: every thread launches the same kernel into its own tensor
    outs = [torch.zeros_like(A) for _ in range(8)]
    def many(c):
        for _ in range(200):
            nested[(1,)](q, (a, (2.5, 3)), None, N=64)
        mm(c)
    ths = [threading.Thread(target=many, args=(c,)) for c in outs]; [t.start() for t in ths]; [t.join() for t in ths]
    H["threads_equal"] = all(torch.equal(c, C) for c in outs)
    # CUDA graph
    if not HIP:
        g = torch.cuda.CUDAGraph(); G = torch.zeros_like(A)
        with torch.cuda.graph(g):
            mm(G)
            nested[(1,)](q, (a, (4.0, 1)), None, N=64)
        G.zero_(); q.zero_(); g.replay(); torch.cuda.synchronize(); digest("graph", G, q)
    if out["cap"][0] >= 9:
        from triton.tools.tensor_descriptor import TensorDescriptor
        @triton.jit
        def tma(o, d, d3, BM: tl.constexpr, BN: tl.constexpr, W):
            m = tl.program_id(0) * BM; n_ = tl.program_id(1) * BN
            v = d.load([m, n_]) + tl.reshape(d3.load([1, m, n_]), (BM, BN))
            tl.store(o + (m + tl.arange(0, BM))[:, None] * W + (n_ + tl.arange(0, BN))[None, :], v)
        for size in (128, 1024):  # below and above the 128 KB rule
            X = torch.randn(size, size, device="cuda", dtype=torch.float32); Y = torch.randn(2, size, size, device="cuda", dtype=torch.float32); Z = torch.zeros_like(X)
            for sw in (0, 1):
                for ctas in (1, 2):
                    dx = TensorDescriptor.from_tensor(X, [64, 32]); dy = TensorDescriptor(Y, Y.shape, Y.stride(), [1, 64, 32])
                    tma[(size // 64, size // 32)](Z, dx, dy, BM=64, BN=32, W=size, num_ctas=ctas); digest(f"tma{size}_{sw}_{ctas}", Z)
            H[f"tma{size}_right"] = bool(torch.equal(Z, X + Y[1]))
    lin = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.GELU(), torch.nn.LayerNorm(512), torch.nn.Linear(512, 256)).cuda().half()
    x = torch.randn(4, 77, 256, device="cuda", dtype=torch.float16)
    comp = torch.compile(lin)
    try:
        with torch.no_grad():
            digest("inductor", comp(x))
    except Exception as e:
        H["inductor"] = type(e).__name__
    out["hash"] = H
    # host cost of a launch, queue never full
    T = {}
    def host(f, k=1000):
        for _ in range(k): f()
        torch.cuda.synchronize(); r = []
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(k): f()
            r.append((time.perf_counter() - t) / k * 1e6); torch.cuda.synchronize()
        return round(statistics.median(r), 2)
    T["launch_small_us"] = host(lambda: nested[(1,)](q, (a, (2.5, 3)), None, N=64))
    T["launch_matmul_wall_us"] = host(lambda: mm(C), 100)
    from triton.runtime.jit import JITFunction  # noqa
    T["torch_add_us"] = host(lambda: torch.add(a, a))
    try:
        nested[(10**6, 10**6, 4)](q, (a, (2.5, 3)), None, N=64); H["too_big"] = "no error"
    except Exception as e:
        H["too_big"] = f"{type(e).__name__}: {e}"
    out["us"] = T
    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("signed", "ctypes"):
        arm(sys.argv[1]); sys.exit()
    vs = [v for v in os.environ.get("TRITONS", "").split(",") if v] or [None]
    bad = 0
    for v in vs:
        if v:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", f"triton=={v}" if sys.platform != "win32" else f"triton-windows=={v}"], check=True)
        got = {}
        for name in ("signed", "ctypes", "ctypes", "signed"):
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            if name == "signed": env["PYTHONPATH"] = os.path.join(HERE, "helper")
            p = subprocess.run([sys.executable, os.path.abspath(__file__), name], capture_output=True, text=True, errors="replace", env=env)
            line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
            if line is None:
                print(f"FAILED {name} triton {v}\n", p.stdout[-1500:], p.stderr[-3500:], flush=True); bad = 1; continue
            r = json.loads(line[7:]); got.setdefault(name, []).append(r); print(line, flush=True)
        if len(got) == 2:
            s, c = got["signed"][0], got["ctypes"][0]
            diff = [k for k in set(s["hash"]) | set(c["hash"]) if s["hash"].get(k) != c["hash"].get(k)]; diff += ["wrong " + k for x in (s, c) for k, v in x["hash"].items() if v is False]
            print("VERDICT triton", s["triton"], s["card"], "hash diff:", diff, "props same:", s["props"] == c["props"], "python used:", c["utils_is_python"], s["utils_is_python"], "us signed/ctypes", [x["us"] for x in got["signed"]], [x["us"] for x in got["ctypes"]], flush=True)
            bad |= bool(diff) or s["props"] != c["props"]
        else: bad = 1
    sys.exit(bad)
