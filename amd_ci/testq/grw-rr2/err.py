"""error against float64 and time of the rope kernels in bf16, eager"""
import os, statistics, sys, time, torch
sys.path[:0] = [os.environ["CORE_TESTS"], os.environ["CORE_TESTS"] + "/_shared"]
import unsloth
import test_decode_fused_rope as T
from unsloth.kernels import qk_norm_rope as QK, rope_embedding as RE
print("ROPE", unsloth.__file__.split("/")[-3], hasattr(RE, "bf16_in_fp32"), torch.cuda.get_device_properties(0).gcnArchName, flush = True)
d, nq, nkv, B, S = 128, 32, 8, 2, 2048
for dtype in (torch.bfloat16, torch.float16):
    torch.manual_seed(0); cos, sin = T._table(4096, d, dtype)
    Q, K = (3 * torch.randn(B, S, n, d, device = "cuda", dtype = dtype) for n in (nq, nkv))
    qn, kn = T._Norm(d, dtype), T._Norm(d, dtype)
    def o(X): c, s = cos[:S].double(), sin[:S].double(); X = X.double().transpose(1, 2); return X * c + torch.cat((-X[..., d // 2:], X[..., :d // 2]), -1) * s
    def bench(f, n = 60):
        t = []
        for i in range(n):
            torch.cuda.synchronize(); a = time.perf_counter(); r = f(); torch.cuda.synchronize(); t.append(time.perf_counter() - a)
        return r, statistics.median(t[10:]) * 1e6
    c, s = cos[:S], sin[:S]
    a, us = bench(lambda: RE.fast_rope_embedding(Q.transpose(1, 2), K.transpose(1, 2), c, s))
    e = float((a[0].double() - o(Q)).abs().mean()); print("fast_rope", dtype, "error", f"{e:.5f}", "us", round(us, 1), flush = True)
    try:
        q, k = Q.clone().requires_grad_(), K.clone().requires_grad_()
        out = QK.Fast_QK_Norm_RoPE.apply(q, k, qn.weight, kn.weight, c, s, torch.empty(0, dtype = torch.int32, device = "cuda"), 1e-6, 1e-6, False)
        want = T._oracle_norm(qn, Q); e = float((out[0].transpose(1, 2).double() - o(want)).abs().mean())
        g = torch.randn_like(out[0]); (gq,) = torch.autograd.grad(out[0], q, g)
        x = Q.double().requires_grad_(); (tq,) = torch.autograd.grad(o(T._oracle_norm(qn, x)).transpose(1, 2), x, g.double())
        _, us = bench(lambda: QK.Fast_QK_Norm_RoPE.apply(Q, K, qn.weight, kn.weight, c, s, torch.empty(0, dtype = torch.int32, device = "cuda"), 1e-6, 1e-6, False))
        print("qk_norm_rope", dtype, "error", f"{e:.5f}", "gradient error", f"{float((gq.double() - tq).norm() / tq.norm()):.6f}", "us", round(us, 1), flush = True)
    except Exception as x: print("qk_norm_rope", dtype, type(x).__name__, str(x)[:300])
