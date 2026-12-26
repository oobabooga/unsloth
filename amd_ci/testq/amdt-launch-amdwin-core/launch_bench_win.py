"""Host time of one launch, Triton's own path against the short one, and both must give the same bits. argv: OUT [N]"""
import json, os, statistics as st, sys, time
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import unsloth, torch, triton
from unsloth.kernels import triton_launch as TL, rms_layernorm as R, rope_embedding as P, swiglu as G, layernorm as LN
from unsloth_zoo import triton_fast_launch as ZL
from unsloth_zoo.gguf_kernels import ops as O
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, ggml_packed_bytes
A = sys.argv[1:] or [os.path.join(os.environ.get("TESTQ_OUT", "."), "launch_bench.json")]; out, N = A[0], int(A[1]) if len(A) > 1 else 1000; d = "cuda"; g = torch.Generator(d).manual_seed(1); dt = torch.bfloat16
rn = lambda *s: torch.randn(*s, device = d, generator = g).to(dt)
packed = torch.randint(0, 255, (ggml_packed_bytes(T.Q4_K, (64, 1024)),), dtype = torch.uint8, device = d, generator = g)
packed.view(-1, 144)[:, :16] = 60   # sane scales
X, W, q, k, cos, sin, e, w2 = rn(64, 1024), rn(1024), rn(2, 16, 64, 64), rn(2, 8, 64, 64), rn(64, 64), rn(64, 64), rn(64, 1024), rn(64, 1024)
def rope(): a, b = torch.empty_like(q), torch.empty_like(k); P._rope_launch(q, a, k, b, cos, sin, None, False, False, True, P._eager_kernel); return a, b
def norm(): return R._rms_forward(X, W, 1e-6, False, R._eager_kernel)
def swb(): return G.swiglu_DWf_DW_dfg_kernel(X.clone(), e.clone(), w2.clone())
C = {"gguf decode": lambda: (O._dequant_triton(packed, int(T.Q4_K), (64, 1024), dt),), "rms norm": norm, "rope": rope, "swiglu": lambda: (G.swiglu_fg_kernel(e, w2),), "swiglu backward": swb}
try:
    from unsloth.kernels import large_head_attention as LH
    Q, K, lo, hi = rn(1, 2, 64, 512), rn(1, 1, 64, 512), torch.zeros(1, 64, dtype = torch.int32, device = d), torch.arange(64, dtype = torch.int32, device = d)[None]
    o0, l0 = LH._fwd_impl(Q, K, K, lo, hi, 0.05); C["large head forward"] = lambda: LH._fwd_impl(Q, K, K, lo, hi, 0.05); C["large head backward"] = lambda: LH._bwd_impl(o0, Q, K, K, o0, l0, lo, hi, 0.05)
except Exception as x: print("LB large head", repr(x)[:300])
zk = (TL._ENABLED, ZL._ENABLED); res = {"triton": triton.__version__, "torch": torch.__version__, "enabled": zk, "cases": {}}; print("LB", res, flush = True)
def flip(on): TL._ENABLED, ZL._ENABLED = (zk if on else (False, False))
def host(f):
    ts = []
    for i in range(N):
        t = time.perf_counter(); r = f(); ts.append(time.perf_counter() - t)
        if i % 40 == 39: del r; torch.cuda.synchronize()
    return round(st.median(ts) * 1e6, 1)
for n, f in C.items():
    try:
        flip(False); ref = [t.clone() for t in f()]; flip(True); before = dict(ZL.FAST_LAUNCH_STATS), len(TL._CACHE); same = [all(torch.equal(a, b) for a, b in zip(f(), ref)) for _ in range(5)]
        us = []
        for on in (False, True, False, True, False): flip(on); us.append(host(f))
        flip(True); same.append(all(torch.equal(a, b) for a, b in zip(f(), ref))); r = {"same_bits": all(same), "us": us, "slow": st.median(us[::2]), "short": st.mean(us[1::2])}
    except Exception as x: r = {"error": repr(x)[:300]}
    flip(True); r["short_on"] = [TL._ENABLED, ZL._ENABLED, len(TL._CACHE), ZL.FAST_LAUNCH_STATS["fast"]]; res["cases"][n] = r; print("LB", n, r, flush = True)
# a view of a storage above 2 GiB: its offsets do not fit 32 bits, so it must not reuse the small tensor's kernel
if torch.version.hip and torch.cuda.mem_get_info()[0] > 6 << 30:
    big = torch.zeros((1 << 31) + (1 << 26), dtype = torch.uint8, device = d); v = big[-(64 * 1024 * 2):].view(dt).view(64, 1024); v.copy_(e); ok = []
    for _ in range(4): ok.append(torch.equal(G.swiglu_fg_kernel(v, w2), G.swiglu_fg_kernel(e, w2)))
    whole = big[: (1 << 31) + (1 << 25)].view(dt).view(-1, 1024); whole.copy_(e.repeat(whole.shape[0] // 64 + 1, 1)[: whole.shape[0]]); g2 = w2[:1].expand(whole.shape[0], 1024)
    res["view above 2 GiB"] = ok
    a, r1 = R._rms_forward(whole, W, 1e-6, False, R._eager_kernel); b, _ = R._rms_forward(whole[-64:].clone(), W, 1e-6, False, R._eager_kernel); res["norm of 2.03 GiB"] = torch.equal(a[-64:], b); print("LB large", res["view above 2 GiB"], res["norm of 2.03 GiB"], flush = True)
bad = [n for n, r in res["cases"].items() if not r.get("same_bits")]; short = [len(TL._CACHE), ZL.FAST_LAUNCH_STATS["fast"]]
print("LB platform", sys.platform, "gpu", torch.cuda.get_device_name(0), "short launch used", short, "kernels in its table", len(TL._CACHE), "NOT THE SAME BITS OR ERROR:", bad); res["ok"] = not bad and sum(short) > 0; json.dump(res, open(out, "w"), indent = 1, default = str); print("VERDICT", "PASS" if res["ok"] else "FAIL", flush = True); sys.exit(0 if res["ok"] else 1)
