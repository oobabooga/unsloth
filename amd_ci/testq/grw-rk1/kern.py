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
    block(5); n = max(1, int(30 / block(5))); T = sorted(block(n) for _ in range(30))
    print("KERN", tag, "|", name, "| ms", f"{st.median(T):.4f}", f"iqr {T[7]:.4f} {T[22]:.4f}", "| first s", f"{first:.2f}", "| error %", *e, flush = True)
g_ = torch.nn.functional.gelu
for sh in ((4096, 8192), (1024, 6144)):
    e, g, dw = (r(sh, device = "cuda", dtype = bf) for _ in range(3)); E6, G6, W6 = e.double(), g.double(), dw.double(); se = torch.sigmoid(E6)
    case(f"SwiGLU forward {sh}", lambda: [S.swiglu_fg_kernel(e, g)], [E6 * se * G6])
    a, b, c = dw.clone(), e.clone(), g.clone()
    def bwd(k): a.copy_(dw); b.copy_(e); c.copy_(g); return k(a, b, c)
    case(f"SwiGLU backward {sh}", lambda: bwd(S.swiglu_DWf_DW_dfg_kernel), [E6 * se * G6, W6 * E6 * se, W6 * G6 * se * (1 + E6 * (1 - se))])
    for m, f, k in (("none", E.geglu_exact_forward_kernel, E.geglu_exact_backward_kernel), ("tanh", E.geglu_approx_forward_kernel, E.geglu_approx_backward_kernel)):
        case(f"GEGLU {m} forward {sh}", lambda: [f(e, g)], [g_(E6, approximate = m) * G6]); case(f"GEGLU {m} backward {sh}", lambda: bwd(k), [g_(E6, approximate = m) * G6, W6 * g_(E6, approximate = m)])
    del e, g, dw, E6, G6, W6, se, a, b, c
sys.path[:0] = [os.environ["CORE_TESTS"], os.environ["CORE_TESTS"] + "/_shared"]
import test_decode_fused_rope as T
class NN(torch.nn.Module): pass
for d, nq, nk, B, L in ((128, 32, 8, 2, 2048), (64, 16, 4, 1, 512)):
    cos, sin = T._table(4096, d, bf); Q, K = (3 * r(B, L, n, d, device = "cuda", dtype = bf) for n in (nq, nk)); qn, kn = T._Norm(d, bf), T._Norm(d, bf); c, s = cos[:L], sin[:L]
    def o(X): X = X.double().transpose(1, 2); return X * c.double() + torch.cat((-X[..., d // 2:], X[..., :d // 2]), -1) * s.double()
    q, k = Q.transpose(1, 2).contiguous().requires_grad_(), K.transpose(1, 2).contiguous().requires_grad_(); go_, gk_ = torch.randn_like(q), torch.randn_like(k)
    case(f"RoPE forward {(B, L, nq, d)}", lambda: RE.fast_rope_embedding(q.detach(), k.detach(), c, s), [o(Q), o(K)])
    case(f"RoPE forward + backward {(B, L, nq, d)}", lambda: torch.autograd.grad(RE.fast_rope_embedding(q, k, c, s), (q, k), (go_, gk_)))
    N = torch.empty(0, dtype = torch.int32, device = "cuda"); x, y = Q.clone().requires_grad_(), K.clone().requires_grad_()
    F = lambda a, b: QK.Fast_QK_Norm_RoPE.apply(a, b, qn.weight, kn.weight, c, s, N, 1e-6, 1e-6, False)
    case(f"QK norm + RoPE forward {(B, L, nq, d)}", lambda: F(Q, K), [o(T._oracle_norm(qn, Q)).transpose(1, 2), o(T._oracle_norm(kn, K)).transpose(1, 2)])
    u = [torch.randn_like(z) for z in F(x, y)]; X = Q.double().requires_grad_(); (tq,) = torch.autograd.grad(o(T._oracle_norm(qn, X)).transpose(1, 2), X, u[0].double())
    case(f"QK norm + RoPE forward + backward {(B, L, nq, d)}", lambda: torch.autograd.grad(F(x, y), (x, y), u), [tq])
    p = torch.full((B, 1), 100, device = "cuda"); q1, k1 = q.detach()[:, :, :1].contiguous(), k.detach()[:, :, :1].contiguous()
    case(f"RoPE one token {(B, 1, nq, d)}", lambda: RE.fast_rope_embedding(q1, k1, cos, sin, p))
