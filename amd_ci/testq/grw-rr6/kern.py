# single kernels in bf16 with the rounded and the cut off product: error against float64 and time per launch, A B B A in one process
import collections, statistics as st, threading, time, torch, unsloth
from unsloth import _triton_dual_issue as D
from triton.runtime import jit as J
cuts, FLAG = D.cuts_bf16_products, threading.local(); D.cuts_bf16_products = lambda a: getattr(FLAG, "on", True) and cuts(a)
real, OFF = J.JITFunction.run, [False]
def run(self, *a, **k):
    if not OFF[0]: return real(self, *a, **k)
    o = self.__dict__.setdefault("_cut_caches", collections.defaultdict(self.create_binder)); w = self.device_caches; self.device_caches = o; FLAG.on = False
    try: return real(self, *a, **k)
    finally: self.device_caches = w; FLAG.on = True
J.JITFunction.run = run; bf = torch.bfloat16; torch.manual_seed(0); sync = torch.cuda.synchronize
def case(name, go, want):
    def err(): o = go(); sync(); return [float(((a.double() - w).norm() / w.norm())) for a, w in zip(o, want)], [float((a.double() * w).sum() / (w * w).sum() - 1) for a, w in zip(o, want)]
    def block(off, n): OFF[0] = off; sync(); t = time.perf_counter(); [go() for _ in range(n)]; sync(); t = (time.perf_counter() - t) / n * 1e3; OFF[0] = False; return t
    now = err(); OFF[0] = True; old = err(); OFF[0] = False; block(False, 3); n = max(1, int(40 / block(True, 3))); A, B = [], []
    for r in range(14):
        for off in ((False, True, True, False) if r % 2 == 0 else (True, False, False, True)): (B if off else A).append(block(off, n))
    f = lambda e: " ".join(f"{100 * x:.3f}" for x in e)
    print("KERN", name, "| error % cut", f(old[0]), "rounded", f(now[0]), "| too small by % cut", f([-x for x in old[1]]), "rounded", f([-x for x in now[1]]), f"| ms cut {st.median(B):.4f} rounded {st.median(A):.4f} cost {100 * (st.median(A) / st.median(B) - 1):.2f}%", flush = True)
from unsloth.kernels import swiglu as S, geglu as E, rms_layernorm as R
for shape in ((4096, 8192), (1024, 6144)):
    e, g, dw = (torch.randn(shape, device = "cuda", dtype = bf) for _ in range(3)); E64, G64, W64 = e.double(), g.double(), dw.double(); se = torch.sigmoid(E64)
    case(f"SwiGLU forward {shape}", lambda: [S.swiglu_fg_kernel(e, g)], [E64 * se * G64])
    case(f"SwiGLU backward {shape}", lambda: S.swiglu_DWf_DW_dfg_kernel(dw.clone(), e.clone(), g.clone()), [E64 * se * G64, W64 * E64 * se, W64 * G64 * se * (1 + E64 * (1 - se))])
    f64 = torch.nn.functional.gelu(E64, approximate = "tanh"); case(f"GEGLU forward {shape}", lambda: [E.geglu_approx_forward_kernel(e, g)], [f64 * G64])
    del E64, G64, W64, se, f64
x = torch.randn(2, 2048, 2048, device = "cuda", dtype = bf); w = (1 + 0.2 * torch.randn(2048, device = "cuda")).to(bf); X = x.double()
class N: weight = w; variance_epsilon = 1e-6
try: case("RMS norm forward (2, 2048, 2048)", lambda: [R.fast_rms_layernorm(N, x)], [X * torch.rsqrt(X.square().mean(-1, keepdim = True) + 1e-6) * w.double()])
except Exception as z: print("KERNFAIL rms", type(z).__name__, str(z)[:200])
