"""probe2.py BACKEND OUT [FILE]: two Windows costs of a cold image / video load, CPU only.
I: imports of a load and of the LTX encoder process, with the time inside each kind of file call (exact timers, no sampling) and with directory stats remembered.
U: how long the whole process stands still when a large mapped file is released, and whether trimming the mapping first (outside the interpreter lock) removes that."""
import ctypes, json, os, statistics as st, subprocess as sp, sys, threading, time
from pathlib import Path
HOOK = r'''
import os, sys, time
_m = os.environ.get("PROBE_MODE", "")
if _m in ("timed", "statmemo", "both"):
    import importlib._bootstrap_external as X, _imp, atexit, json
    C = {}
    def timed(name, f):
        c = C.setdefault(name, [0, 0.0]); pc = time.perf_counter
        def g(*a, **k):
            t = pc()
            try: return f(*a, **k)
            finally: c[0] += 1; c[1] += pc() - t
        return g
    if _m in ("statmemo", "both"):
        real, memo, now, hits = X._path_stat, {}, time.monotonic, C.setdefault("memo hits", [0, 0.0])
        def stat(p):   # directories only: FileFinder asks for its folder's mtime on every module
            if isinstance(p, str) and not p.endswith((".py", ".pyc", ".pyd", ".pyw", ".so")):
                h = memo.get(p)
                if h is not None and now() - h[1] < 30: hits[0] += 1; return h[0]
                r = real(p)
                if (r.st_mode & 0o170000) == 0o040000: memo[p] = (r, now())
                return r
            return real(p)
        X._path_stat = stat
    if _m in ("timed", "both"):
        X._path_stat = timed("stat", X._path_stat)
        X._compile_bytecode = timed("unmarshal", X._compile_bytecode)
        X.FileLoader.get_data = timed("read file", X.FileLoader.get_data)
        X.FileFinder._fill_cache = timed("list folder", X.FileFinder._fill_cache)
        X.FileFinder.find_spec = timed("find in one folder (all of it)", X.FileFinder.find_spec)
        X.PathFinder.find_spec = timed("PathFinder (all of it)", X.PathFinder.find_spec)
        X.ExtensionFileLoader.create_module = timed("load .pyd", X.ExtensionFileLoader.create_module)
        X.SourceFileLoader.source_to_code = timed("compile source", X.SourceFileLoader.source_to_code)
    atexit.register(lambda: print("CALLS " + json.dumps({k: [v[0], round(v[1], 3)] for k, v in C.items()}) + " finders " + str([type(f).__name__ if not isinstance(f, type) else f.__name__ for f in sys.meta_path]) + " path " + str(len(sys.path)), flush = True))
'''
def imports(B, OUT, N):
    (OUT / "hook").mkdir(exist_ok = True); (OUT / "hook/sitecustomize.py").write_text(HOOK, encoding = "utf-8"); (OUT / "home").mkdir(exist_ok = True)
    E = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "PYTHONPATH")}
    E.update(UNSLOTH_STUDIO_HOME = str(OUT / "home"), PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8", PYTHONPATH = str(OUT / "hook")); D = {}
    def go(kind, mode, keep = True):
        q = sp.run([sys.executable, str(Path(__file__).with_name("seq_i.py")), str(B), kind], env = {**E, "PROBE_MODE": mode}, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
        s = [l for l in q.stdout.splitlines() if l.startswith(("SEQ ", "CALLS "))]
        if not s: return print("FAILED", kind, mode, q.stderr[-1500:], flush = True)
        v = json.loads(s[0][4:]); print("RUN", kind, mode or "stock", v["load"], json.dumps(v["parts"]), *s[1:], flush = True)
        if keep: D.setdefault((kind, mode or "stock"), []).append(v["load"])
    for k in ("klein", "worker"): go(k, "", False)
    for i in range(N):
        for k in ("klein", "worker"):
            for m in (("", "statmemo") if i % 2 == 0 else ("statmemo", "")): go(k, m)
    for k in ("klein", "worker"): go(k, "timed"); go(k, "both")
    for (k, m), v in sorted(D.items()): print("SUM imports", k, f"{m:9}", "median", round(st.median(v), 2), sorted(v), flush = True)
def unmap(OUT, FILE):
    import torch
    own = FILE is None or not os.path.exists(FILE)
    if own:
        FILE = str(OUT / "big.bin"); b = os.urandom(1 << 26)
        with open(FILE, "wb") as f:
            for _ in range(96): f.write(b)     # 6 GiB
    n = os.path.getsize(FILE); print("U file GiB", round(n / 2**30, 2), "own" if own else "model file", flush = True); D = {}
    ticks = []; stop = threading.Event()
    def tick():
        while not stop.is_set(): ticks.append(time.perf_counter()); time.sleep(.002)
    threading.Thread(target = tick, daemon = True).start()
    k32 = ctypes.WinDLL("kernel32", use_last_error = True) if os.name == "nt" else None
    if k32: k32.VirtualUnlock.argtypes = (ctypes.c_void_p, ctypes.c_size_t); k32.VirtualUnlock.restype = ctypes.c_int
    def trim(ptr, size, step = 64 << 20):
        e = set()
        for o in range(0, size, step):
            if k32: k32.VirtualUnlock(ptr + o, min(step, size - o)) or e.add(ctypes.get_last_error())
        return e
    def one(arm, keep = True):
        s = torch.UntypedStorage.from_file(FILE, shared = False, nbytes = n); t = torch.empty(0, dtype = torch.uint8).set_(s); a = time.perf_counter(); c = torch.zeros((), dtype = torch.int64)
        for o in range(0, n, 1 << 30): c += t[o : o + (1 << 30)][::4096].sum(dtype = torch.int64)
        touch = time.perf_counter() - a; e = set(); tr = 0.0
        if arm != "plain":
            a = time.perf_counter(); e = trim(s.data_ptr(), n); tr = time.perf_counter() - a
        time.sleep(.05); a = time.perf_counter(); del t, s; d = time.perf_counter() - a; time.sleep(.05); z = time.perf_counter()
        g = lambda x, y: max([q - p for p, q in zip(ticks, ticks[1:]) if x <= q <= y] or [0])
        r = {"arm": arm, "touch_s": round(touch, 2), "trim_s": round(tr, 3), "release_s": round(d, 3), "longest_standstill_s": round(g(a - .05 - tr, z), 3), "trim_errors": sorted(e)}; print("U", json.dumps(r), flush = True)
        if keep: D.setdefault(arm, []).append((r["longest_standstill_s"], r["trim_s"], r["release_s"]))
    one("plain", False)
    for a in ("plain", "trim", "trim", "plain", "plain", "trim"): one(a)
    stop.set()
    for a, v in D.items(): print("SUM release", a, "standstill", sorted(x[0] for x in v), "trim", sorted(x[1] for x in v), "release", sorted(x[2] for x in v), flush = True)
    if own: os.unlink(FILE)
if __name__ == "__main__":
    B, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); OUT.mkdir(parents = True, exist_ok = True)
    unmap(OUT, sys.argv[3] if len(sys.argv) > 3 else None); imports(B, OUT, 3); print("PROBE2_DONE", flush = True)
