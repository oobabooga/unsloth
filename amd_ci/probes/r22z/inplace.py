"""proto.py [cuda|cpu]: is a mutating custom op put in place by Inductor, only where the base output has no other reader; bits and time against addmm."""
import sys, time, torch, statistics as st
dev = sys.argv[1] if len(sys.argv) > 1 else "cuda" if torch.cuda.is_available() else "cpu"; torch.set_grad_enabled(False); print(torch.__version__, dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
SEEN = []
@torch.library.custom_op("r22z::add_", mutates_args = ("out",), schema = "(Tensor(a!) out, Tensor h, Tensor b) -> ()")
def add_(out, h, b): SEEN.append(out.untyped_storage().data_ptr()); torch.addmm(out, h, b.t(), out = out)
@add_.register_fake
def _(out, h, b): return None
HELD = []
def base(x, w): y = x @ w.t(); return y
def old(x, w, a, b, s, keep): y = base(x, w); z = torch.addmm(y, ((x @ a.t()).float() * s).to(x.dtype), b.t()); return (z.tanh(), y) if keep else (z.tanh(),)
def new(x, w, a, b, s, keep):
    y = base(x, w); h = ((x @ a.t()).float() * s).to(x.dtype); out = y.clone(); torch.ops.r22z.add_(out, h, b); return (out.tanh(), y) if keep else (out.tanh(),)
def alias_old(x, w, a, b, s, keep): return (torch.addmm(w[: x.shape[0]], ((x @ a.t()).float() * s).to(x.dtype), b.t()[:, : w.shape[1]]).tanh(),)  # a base output that is a view of a weight
def alias_new(x, w, a, b, s, keep): out = w[: x.shape[0]].clone(); torch.ops.r22z.add_(out, ((x @ a.t()).float() * s).to(x.dtype), b[: w.shape[1]]); return (out.tanh(),)
new_keep = new
M, K, N, R = (4096, 3072, 18432, 32) if dev == "cuda" else (300, 256, 512, 32); dt = torch.bfloat16 if dev == "cpu" or torch.cuda.is_bf16_supported(including_emulation = False) else torch.float16; print(dt)
r = lambda *s: torch.randn(*s, device = dev).to(dt); x, w, a, b, s = r(M, K), r(N, K) * .01, r(R, K) * .05, r(N, R) * .5, torch.tensor(.8, device = dev)
def t(f, n = 10):
    if dev == "cuda": torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    o = []
    for _ in range(n):
        q = time.perf_counter(); f(); dev == "cuda" and torch.cuda.synchronize(); o.append((time.perf_counter() - q) * 1e3)
    return round(st.median(o), 3), torch.cuda.max_memory_allocated() >> 20 if dev == "cuda" else 0
fo, fn, fk = torch.compile(old), torch.compile(new), torch.compile(new_keep)
A, B = fo(x, w, a, b, s, False), fn(x, w, a, b, s, False); print("compiled, bits equal:", torch.equal(A[0], B[0]), "eager:", torch.equal(old(x, w, a, b, s, False)[0], new(x, w, a, b, s, False)[0]))
A, B = fo(x, w, a, b, s, True), fk(x, w, a, b, s, True); print("base output also returned:", [torch.equal(p, q) for p, q in zip(A, B)])
w0 = w.clone(); fa, fb = torch.compile(alias_old), torch.compile(alias_new); ok = [torch.equal(fa(x, w, a, b, s, False)[0], fb(x, w, a, b, s, False)[0]) for _ in range(2)]; print("base output is a view of a weight:", ok, "weight untouched", torch.equal(w, w0))
SEEN.clear(); fn(x, w, a, b, s, False); print("op ran", len(SEEN))
A = B = None
for nm, f in (("compiled addmm", lambda: fo(x, w, a, b, s, False)), ("compiled in place", lambda: fn(x, w, a, b, s, False)), ("compiled addmm", lambda: fo(x, w, a, b, s, False)), ("compiled in place", lambda: fn(x, w, a, b, s, False)), ("eager addmm", lambda: old(x, w, a, b, s, False)), ("eager in place", lambda: new(x, w, a, b, s, False))): f(); print(nm, "ms, peak MiB:", *t(f))
if dev == "cuda":  # the same blocks replayed as CUDA graphs
    for nm, f in (("old", old), ("new", new)):
        torch._dynamo.reset(); g = torch.compile(f, mode = "reduce-overhead"); out = []
        for i in range(6): torch.compiler.cudagraph_mark_step_begin(); out.append(g(x, w, a, b, torch.tensor(.8 if i < 4 else .3, device = dev), True)[0].clone())
        want = [old(x, w, a, b, torch.tensor(v, device = dev), True)[0] for v in (.8, .3)]; print("CUDA graphs", nm, "bits equal to eager addmm:", [torch.equal(o, want[i >= 4]) for i, o in enumerate(out)])
    torch._dynamo.reset()
# the codegen: is there a clone in front of the op?
import torch._inductor, logging, io; from torch._logging import set_logs; buf = io.StringIO(); hd = logging.StreamHandler(buf); set_logs(output_code = True); logging.getLogger('torch._inductor').propagate = False; [l.addHandler(hd) for l in [logging.getLogger("torch._inductor"), logging.getLogger("torch._inductor.compile_fx"), logging.getLogger("torch._inductor.compile_fx.output_code")]]
torch._dynamo.reset(); torch.compile(new)(x, w, a, b, s, False); src = buf.getvalue(); i = src.find("def call("); print("\n".join(l[-170:] for l in src[i:].splitlines()[:26]))
