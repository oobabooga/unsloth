# dualplug.py : with PYTHONPATH and `import dualplug` (or pytest -p dualplug) every Triton launch whose code holds an unsafe dual instruction runs repaired (twice) and unrepaired (RUNS times) on the same inputs; the bits are compared
import atexit, collections, json, os, re, threading, torch, unsloth
from unsloth import _triton_dual_issue as D
from triton.runtime import jit as J
split = D.split_unsafe_pairs
def marked(asm):   # the repaired code says how many pairs it had, also when it comes from the cache on the disk
    text, a, b = split(asm); return (text + f"\n; REPAIRED {a + b}\n" if a + b else text), a, b
D.split_unsafe_pairs = marked
real_arch, FLAG = D.affected_arch, threading.local(); assert D.install()
D.affected_arch = lambda arch: getattr(FLAG, "on", True) and real_arch(arch)
RUNS, PER_SHAPE, PER_NAME, SIZE = int(os.environ.get("DUAL_RUNS", 5)), int(os.environ.get("DUAL_PER_SHAPE", 3)), int(os.environ.get("DUAL_PER_NAME", 40)), 600 << 20
real, S, seen, OUT, busy = J.JITFunction.run, {}, collections.Counter(), os.environ.get("DUAL_OUT", ".") + f"/dual_{os.getpid()}.txt", threading.local()
def pairs(k):
    k = k.result() if hasattr(k, "result") else k; n = getattr(k, "_pairs", None)
    if n is None: m = re.search(r"; REPAIRED (\d+)", k.asm["amdgcn"]); n = k._pairs = (int(m[1]) if m else 0,)
    return n
def bits(t): return t.contiguous().view(-1).view(torch.uint8) if t.numel() and t.dim() else t.reshape(-1).view(torch.uint8)
def unfixed(self, a, k):
    other = self.__dict__.setdefault("_dual_caches", collections.defaultdict(self.create_binder)); was = self.device_caches; self.device_caches = other; FLAG.on = False
    try: return real(self, *a, **k)
    finally: self.device_caches = was; FLAG.on = True
def write():
    with open(OUT, "w") as f:
        for n, s in S.items(): f.write("DUAL " + json.dumps(dict(name = n, **s)) + "\n")
def run(self, *a, **k):
    if k.get("warmup") or getattr(busy, "on", False): return real(self, *a, **k)
    ts, ptr = [], set()
    for v in list(a) + [v for v in k.values()]:
        if isinstance(v, torch.Tensor) and v.is_cuda and v.numel() and (v.data_ptr(), v.numel()) not in ptr: ptr.add((v.data_ptr(), v.numel())); ts.append(v.detach())
    name = getattr(self, "_fn_name", None) or self.fn.__name__; s = S.setdefault(name, dict(launches = 0, pairs = None, checked = 0, unstable = 0, runs = 0, wrong_runs = 0, wrong_inputs = 0, worst = 0.0, note = "")); s["launches"] += 1
    shape = (name, tuple(tuple(t.shape) for t in ts)); do = seen[shape] < PER_SHAPE and s["checked"] < PER_NAME and sum(t.numel() * t.element_size() for t in ts) < SIZE and not torch.compiler.is_compiling()
    if s["pairs"] == 0 and seen[shape]: do = False
    if not do: return real(self, *a, **k)
    seen[shape] += 1; busy.on = True
    try:
        with torch.no_grad():
            back = [t.clone() for t in ts]; r = real(self, *a, **k); p = sum(pairs(r)) if r is not None else 0; s["pairs"] = max(s["pairs"] or 0, p)
            if not p: return r
            torch.cuda.synchronize(); good = [t.clone() for t in ts]
            def again(f):
                for t, b in zip(ts, back): t.data.copy_(b)
                f(); torch.cuda.synchronize(); return [not torch.equal(bits(t), bits(g)) for t, g in zip(ts, good)]
            s["checked"] += 1; s["note"] = "last: " + str([(str(t.dtype)[6:], tuple(t.shape)) for t in ts])[:300]; write()
            if any(again(lambda: real(self, *a, **k))): s["unstable"] += 1
            else:
                bad = 0
                for _ in range(RUNS):
                    w = again(lambda: unfixed(self, a, k)); s["runs"] += 1
                    if any(w):
                        bad += 1
                        for t, g, x in zip(ts, good, w):
                            if x and t.is_floating_point(): d = (t.double() - g.double()).abs(); s["worst"] = max(s["worst"], float(torch.nan_to_num(d, nan = 1e30, posinf = 1e30).max() / g.double().abs().max().clamp_min(1e-30)))
                s["wrong_runs"] += bad; s["wrong_inputs"] += bad > 0
            for t, g in zip(ts, good): t.data.copy_(g)
            write(); return r
    finally: busy.on = False
J.JITFunction.run = run; atexit.register(write); print("DUALPLUG on", OUT, flush = True)
