"""Training attention at Qwen3 / Llama / Gemma shapes: torch's flash and efficient (AOTriton on ROCm), flex, and Unsloth's tiled flash kernel
(large_head_attention) over a tile sweep. Forward and backward apart, error against fp32 math. argv: OUT [--cpu]"""
import itertools, json, sys, time, traceback
import unsloth, torch, triton
import torch.nn.functional as F
from torch.nn.attention import SDPBackend as SB, sdpa_kernel
from unsloth.kernels import large_head_attention as lh
dev, dt = "cuda", torch.bfloat16
P = torch.cuda.get_device_properties(0)
r = {"torch": torch.__version__, "hip": torch.version.hip, "arch": getattr(P, "gcnArchName", P.name), "triton": triton.__version__, "rows": {}, "sweep": {}, "errors": []}
save = lambda: json.dump(r, open(sys.argv[1], "w"), indent = 1)
sync = torch.cuda.synchronize


def timed(fn, budget = 0.03, reps = 5):
    fn(); sync(); t = time.perf_counter(); fn(); sync()
    n = max(1, min(300, int(budget / max(time.perf_counter() - t, 1e-6)))); v = []
    for _ in range(reps):
        sync(); t = time.perf_counter()
        for _ in range(n): fn()
        sync(); v.append((time.perf_counter() - t) / n * 1e6)
    return round(sorted(v)[reps // 2], 1)


def inputs(H, KV, D, L):
    g = torch.Generator(device = dev).manual_seed(0)
    f = lambda h: torch.randn(1, L, h, D, device = dev, dtype = torch.float32, generator = g).to(dt).transpose(1, 2).contiguous().requires_grad_()
    return f(H), f(KV), f(KV), torch.randn(1, H, L, D, device = dev, generator = g).to(dt)


def segments(q, k, v, segs, kern, dtype = None):
    # the product's own packed path: equal neighbouring lengths run as one batched call
    from unsloth.utils.attention_dispatch import _sdpa_packed_segments
    with sdpa_kernel(kern):
        out = _sdpa_packed_segments(q, k, v, tuple(segs), n_groups = q.shape[1] // k.shape[1], is_causal = True, sliding_window = None, sdpa_kwargs = {}, training = True)
    return out.transpose(1, 2)


def intervals(segs):
    lo = torch.cat([torch.full((n,), sum(segs[:i])) for i, n in enumerate(segs)]).int().to(dev)[None]
    return lo, torch.arange(sum(segs), device = dev, dtype = torch.int32)[None]


def ours(q, k, v, lo, hi): return lh.large_head_attention(q, k, v, lo, hi).transpose(1, 2)


def arm(fwd, q, k, v, g, ref):
    with torch.no_grad(): f = timed(lambda: fwd())
    def both(): return torch.autograd.grad(fwd(), (q, k, v), g)
    t = timed(both); o = fwd().detach(); got = [o, *both()]
    e = [round(((a.float() - b).norm() / b.norm()).item(), 5) for a, b in zip(got, ref)]
    return {"fwd_us": f, "fwd+bwd_us": t, "err_o_dq_dk_dv": e}


SHAPES = [("qwen3-0.6B", 16, 8, 128, [800]), ("qwen3-0.6B 2 rows", 16, 8, 128, [860, 740]), ("qwen3-0.6B 8 packed equal", 16, 8, 128, [250] * 8), ("qwen3-0.6B 8 packed mixed", 16, 8, 128, [310, 190, 275, 225, 330, 170, 290, 210]), ("qwen3 2k", 16, 8, 128, [2048]),
          ("llama-1B", 32, 8, 64, [800]), ("llama-1B 2k", 32, 8, 64, [2048]), ("8B 2k", 32, 8, 128, [2048])]
FW = [(32, 32, 4, 2), (64, 32, 4, 2), (64, 64, 4, 2), (64, 64, 8, 2), (32, 64, 4, 2), (128, 64, 4, 2), (128, 128, 8, 1), (64, 64, 4, 1), (64, 64, 2, 2)]
BW = [(32, 32, 4, 1), (32, 64, 4, 1), (64, 64, 4, 1), (64, 64, 8, 1), (64, 32, 4, 1), (32, 64, 8, 1), (64, 64, 4, 2), (64, 128, 8, 1), (128, 64, 8, 1)]
best = {}


def use(D, **t): lh._TILES[D] = {"x": t}; lh._TILE_CLASS[0] = "x"


for name, H, KV, D, segs in SHAPES:
    L = sum(segs); q, k, v, g = inputs(H, KV, D, L); lo, hi = intervals(segs); row = r["rows"][f"{name} H{H}/{KV} D{D} {segs[:3]}"] = {}
    try:
        qf, kf, vf = (x.detach().float().requires_grad_() for x in (q, k, v)); o = segments(qf, kf, vf, segs, SB.MATH)
        ref = [o.detach(), *torch.autograd.grad(o, (qf, kf, vf), g.float())]; del o, qf, kf, vf
        for n, kern in (("flash", SB.FLASH_ATTENTION), ("efficient", SB.EFFICIENT_ATTENTION)):
            try: row[n] = arm(lambda: segments(q, k, v, segs, kern), q, k, v, g, ref)
            except Exception as e: row[n] = str(e)[:200]
            save()
        if D not in best or name.endswith("2k"):   # sweep each kernel alone at two lengths
            o, lse = lh._fwd_impl(q.detach(), k.detach(), v.detach(), lo, hi, D ** -0.5); sw = r["sweep"][name] = {}; got = {}
            for c in FW:
                try: use(D, fwd = c, dq = BW[0], dkdv = BW[0]); got["fwd", c] = timed(lambda: lh._fwd_impl(q.detach(), k.detach(), v.detach(), lo, hi, D ** -0.5))
                except Exception as e: got["fwd", c] = None; r["errors"].append([name, "fwd", c, str(e)[:160]])
                if lh._TILE_CLASS[0] is None: got["fwd", c] = None
            for kind in ("dq", "dkdv", "dk", "dv"):
                for c in BW:
                    # one kernel per launch count: time the whole backward with the others fixed, differences rank the tile
                    t = {"fwd": FW[0], "dq": (32, 32, 4, 1), "dkdv": (32, 32, 4, 1)}
                    if kind in ("dk", "dv"): t = {"fwd": FW[0], "dq": (32, 32, 4, 1), "dk": (32, 32, 4, 1), "dv": (32, 32, 4, 1)}
                    t[kind] = c
                    try: use(D, **t); got[kind, c] = timed(lambda: lh._bwd_impl(g, q.detach(), k.detach(), v.detach(), o, lse, lo, hi, D ** -0.5), 0.02, 3)
                    except Exception as e: got[kind, c] = None; r["errors"].append([name, kind, c, str(e)[:160]])
                    if lh._TILE_CLASS[0] is None: got[kind, c] = None
                save()
            for (kd, c), us in got.items(): sw[f"{kd} {c}"] = us
            pick = {kd: min((us, c) for (k2, c), us in got.items() if k2 == kd and us) for kd in ("fwd", "dq", "dkdv", "dk", "dv")}
            two = pick["dk"][0] + pick["dv"][0] - got["dk", (32, 32, 4, 1)]
            b = {"fwd": pick["fwd"][1], "dq": pick["dq"][1]}
            b.update({"dkdv": pick["dkdv"][1]} if pick["dkdv"][0] <= two else {"dk": pick["dk"][1], "dv": pick["dv"][1]})
            sw["picked"] = str(b); best[D] = b
        use(D, **best[D]); row["ours"] = arm(lambda: ours(q, k, v, lo, hi), q, k, v, g, ref); row["ours"]["tiles"] = str(best[D])
        if L <= 2048 and D == 128 or D == 64:
            from torch.nn.attention.flex_attention import create_block_mask, flex_attention
            from unsloth_zoo.rocm_flex_static import compile_static_flex
            l0 = lo[0]; bm = create_block_mask(lambda b, h, i, j: (i >= j) & (j >= l0[i]), None, None, L, L, device = dev); G = H // KV
            fx = compile_static_flex(lambda a, b, c, m: flex_attention(a, b.repeat_interleave(G, 1), c.repeat_interleave(G, 1), block_mask = m), training = True)
            row["flex"] = arm(lambda: fx(q, k, v, bm), q, k, v, g, ref)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {str(e)[:300]}"; traceback.print_exc()
    print(name, json.dumps(row), flush = True); save()
    del q, k, v, g
print("ATTN done", flush = True)
