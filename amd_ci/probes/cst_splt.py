"""splt.py: `import splt` first. Where the seconds of torch.compile go: per graph (torch's own dynamo_timed counters, taken as differences between compile
start and end) and by stack samples (collapsed stacks, threads that wait are left out). SPLT_OUT = output json."""
import atexit, collections, json, os, sys, threading, time
OUT = os.environ.get("SPLT_OUT", "splt.json"); T0 = time.time(); COMP = []; STACKS = collections.Counter(); JIT = []; KERN = []; RUN = [True]; MARK = []; HZ = float(os.environ.get("SPLT_HZ", "50"))
def mark(t): MARK.append((round(time.time() - T0, 2), t))
def _short(c):
    f = c.co_filename.replace("\\", "/"); f = f.split("site-packages/")[-1] if "site-packages/" in f else "/".join(f.split("/")[-2:]); return f + ":" + c.co_name
_N = {}
import gc
GC = {0: [0, 0.0], 1: [0, 0.0], 2: [0, 0.0]}; _g = [0.0]
def _gc(phase, info):
    if phase == "start": _g[0] = time.perf_counter()
    else: x = GC[info["generation"]]; x[0] += 1; x[1] += time.perf_counter() - _g[0]
gc.callbacks.append(_gc)
def gc_s(): return round(sum(v[1] for v in GC.values()), 3)
# A sampler only runs when it gets the GIL: with the default 5 ms switch interval samples pile up on calls that release it.
if HZ > 0: sys.setswitchinterval(5e-5)
DIRECT = {}
def direct(o, n, tag = None):
    f = getattr(o, n); s = DIRECT.setdefault(tag or n, [0, 0.0]); main = threading.main_thread().ident
    def w(*a, **k):
        if threading.get_ident() != main: return f(*a, **k)
        t = time.perf_counter()
        try: return f(*a, **k)
        finally: s[0] += 1; s[1] += time.perf_counter() - t
    setattr(o, n, w)
if os.environ.get("SPLT_DIRECT") == "1": direct(os, "makedirs")
def sampler():
    me = threading.get_ident(); last = time.perf_counter()
    while RUN[0]:
        time.sleep(1 / HZ); now = time.perf_counter(); dt = now - last; last = now
        for i, f in sys._current_frames().items():
            if i == me or f.f_code.co_filename.endswith(("_monitor.py", "splt.py")): continue
            k = []
            while f is not None: k.append(f.f_code); f = f.f_back
            if k[0].co_name == "wait" and len(k) < 12: continue
            STACKS[tuple(k)] += dt
if HZ > 0: threading.Thread(target = sampler, daemon = True, name = "splt").start()
def install():
    import torch, torch._dynamo.utils as U
    from torch._dynamo import callback as cb
    if os.environ.get("SPLT_DIRECT") == "1":
        import torch._subclasses.fake_tensor as FT, torch._inductor.codecache as CC, torch._inductor.runtime.cache_dir_utils as CD
        for n in ("_get_output_tensor_from_cache_entry", "_make_cache_entry", "_cached_dispatch_impl"): hasattr(FT.FakeTensorMode, n) and direct(FT.FakeTensorMode, n)
        hasattr(CC, "sha256_hash") and direct(CC, "sha256_hash")
    C = U.cumulative_time_spent_ns; opened = {}
    def snap(): return dict(C)
    @cb.on_compile_start
    def a(*x): opened.setdefault(threading.get_ident(), []).append((time.perf_counter(), snap(), gc_s(), time.thread_time()))
    @cb.on_compile_end
    def b(*x):
        s = opened.get(threading.get_ident())
        if not s: return
        t, c0, g0, u0 = s.pop()
        if not s: COMP.append(dict(cpu = round(time.thread_time() - u0, 2), gc = round(gc_s() - g0, 2), at = round(time.time() - T0, 2), s = round(time.perf_counter() - t, 3), thread = threading.current_thread().name, parts = {k: round((v - c0.get(k, 0)) / 1e9, 3) for k, v in C.items() if v - c0.get(k, 0) > 5e6}))
    try:
        import triton.runtime.jit as J
        nm = '_call_triton_compiler' if hasattr(J.JITFunction, '_call_triton_compiler') else 'compile'; o = getattr(J.JITFunction, nm) if nm != 'compile' else None
        if o is None: raise LookupError('triton ' + str(getattr(__import__('triton'), '__version__', '')))
        def w(self, *a, **k):
            t = time.perf_counter()
            try: return o(self, *a, **k)
            finally: JIT.append((round(time.time() - T0, 1), self._fn_name.split(".")[-1], round(time.perf_counter() - t, 3)))
        J.JITFunction._call_triton_compiler = w
    except Exception as e: print("SPLT no jit hook", repr(e))
    try:
        import torch._inductor.async_compile as A
        o2 = A._add_triton_kernel_info
        def w2(name, info): KERN.append((round(time.time() - T0, 1), name, info.get("compile_time_us"))); return o2(name, info)
        A._add_triton_kernel_info = w2
    except Exception as e: print("SPLT no kernel hook", repr(e))
def report():
    print("DIRECT", {k: (v[0], round(v[1], 2)) for k, v in DIRECT.items()}, flush = True)
    if not RUN[0]: return
    RUN[0] = False
    if "torch._dynamo.utils" not in sys.modules: return
    st = [(";".join(_short(c) for c in reversed(k)), round(v, 2)) for k, v in STACKS.most_common(60000)] if HZ > 0 else []
    N = {}; st = [[[N.setdefault(x, len(N)) for x in a.split(";")], b] for a, b in st]
    tot = collections.Counter()
    for c in COMP: tot.update(c["parts"])
    import torch._dynamo.utils as U
    r = dict(total = round(time.time() - T0, 1), graphs = len(COMP), compile_s = round(sum(c["s"] for c in COMP), 1), compile_cpu = round(sum(c['cpu'] for c in COMP), 1), parts = {k: round(v, 1) for k, v in tot.most_common(60)}, jit_n = len(JIT), jit_s = round(sum(x[2] for x in JIT), 1), kern_n = len(KERN), kern_s = round(sum((x[2] or 0) for x in KERN) / 1e6, 1), marks = MARK, gc = {k: (v[0], round(v[1], 2)) for k, v in GC.items()}, gc_in_compile = round(sum(c['gc'] for c in COMP), 2), frozen = gc.get_freeze_count(), objects = len(gc.get_objects()))
    print("SPLT", json.dumps(r), flush = True)
    try: r["counters"] = {k: dict(v) for k, v in U.counters.items() if k in ("inductor", "aot_autograd", "stats", "frames")}
    except Exception: pass
    json.dump(dict(r, comp = COMP, jit = JIT, kern = KERN, names = list(N), stacks = st), _f := __import__("gzip").open(OUT + ".gz", "wt")); _f.close()
    if HZ > 0: sys.stdout.flush(); os._exit(0)   # the sampler thread can crash the interpreter while it shuts down
atexit.register(report)
