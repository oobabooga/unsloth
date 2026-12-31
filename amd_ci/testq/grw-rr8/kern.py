# one tree per process: error against float64 (bf16), time per launch of the changed kernels; argv: tag
import os, sys, time, statistics as st, torch
import unsloth
from unsloth.kernels import swiglu as S, geglu as E, qk_norm_rope as QK, rope_embedding as RE
tag = sys.argv[1]; bf = torch.bfloat16; sync = torch.cuda.synchronize; torch.manual_seed(0); r = torch.randn
print("TREE", tag, unsloth.__file__, hasattr(RE, "bf16_in_fp32"), flush = True)
def case(name, go, want = None):
    t0 = time.perf_counter(); o = go(); sync(); first = time.perf_counter() - t0
    e = [f"{100 * float((a.double() - w).norm() / w.norm()):.3f}" for a, w in zip(o, want)] if want else []
    def block(n): sync(); t = time.perf_counter(); [go() for _ in range(n)]; sync(); return (time.perf_counter() - t) / n * 1e3
    block(5); n = max(1, int(30 / block(5))); T = sorted(block(n) for _ in range(60))
    print("KERN", tag, "|", name, "| ms", f"{st.median(T):.4f}", f"iqr {T[7]:.4f} {T[22]:.4f}", "| first s", f"{first:.2f}", "| error %", *e, flush = True)
g_ = torch.nn.functional.gelu
for sh in ((4096, 8192), (1024, 6144), (8192, 12288)):
    e, g, dw = (r(sh, device = "cuda", dtype = bf) for _ in range(3)); E6, G6, W6 = e.double(), g.double(), dw.double(); se = torch.sigmoid(E6)
    case(f"SwiGLU forward {sh}", lambda: [S.swiglu_fg_kernel(e, g)], [E6 * se * G6])
    a, b, c = dw.clone(), e.clone(), g.clone()
    def bwd(k): a.copy_(dw); b.copy_(e); c.copy_(g); return k(a, b, c)
    case(f"SwiGLU backward {sh}", lambda: bwd(S.swiglu_DWf_DW_dfg_kernel), [E6 * se * G6, W6 * E6 * se, W6 * G6 * se * (1 + E6 * (1 - se))])
    for m, f, k in (("none", E.geglu_exact_forward_kernel, E.geglu_exact_backward_kernel), ("tanh", E.geglu_approx_forward_kernel, E.geglu_approx_backward_kernel)):
        case(f"GEGLU {m} forward {sh}", lambda: [f(e, g)], [g_(E6, approximate = m) * G6]); case(f"GEGLU {m} backward {sh}", lambda: bwd(k), [g_(E6, approximate = m) * G6, W6 * g_(E6, approximate = m)])
    del e, g, dw, E6, G6, W6, se, a, b, c
print("KERN end", flush = True)
