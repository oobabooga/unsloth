"""Which GGUF types lose a small LoRA on a Radeon: share of a 0.02% LoRA that arrives through the real entry point (training rows and 1 to 16 rows as while writing), added after the product against inside the kernel, and the time of both. lshare3.py [OUT.json]"""
import json, os, statistics as st, sys, time
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["TESTQ_OUT"], "lshare3.json"); sys.argv = [sys.argv[0], OUT]; os.environ.update(ONLY = "none", PROCS = "0", MORE = "1"); os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import torch
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "rsweep.py")).read().split("if WARM:")[0])
F = [("gguf", t) for t in SMALL + BIG]; F = [f for f in F if not os.environ.get("TYPES") or name(f) in os.environ["TYPES"].split(",")]
real = o._rocm_adds_after; INSIDE = [True]; o._rocm_adds_after = lambda *a: False if INSIDE[0] else real(*a)
SHAPES = {"up": (1024, 2048), "down": (2048, 512), "gemma_up": (1408, 2816), "gemma_down": (2816, 704)}; SHAPES = {k: v for k, v in SHAPES.items() if k in os.environ.get("CASES", "up,down").split(",")}
PER = [float(v) for v in os.environ.get("ROWS", "0.0625,8,32,64,256").split(",")]; res = []; LIMIT = float(os.environ.get("LIMIT_S", 1e9))
def once(fn, k):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(k): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / k * 1e3
print("L3 CARD", torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).gcnArchName, torch.__version__, triton.__version__, flush = True)
for f in F:
    if time.time() - T0 > LIMIT: print("L3 LEFT OUT", name(f)); continue
    t1 = time.time()
    for case, sh in SHAPES.items():
        if sh[1] % GGML_BLOCK[f[1]][0]: continue
        p = stack(f, sh); N, K = sh; W = o._dequantize_impl(p[:4], f[1], (4, N, K), torch.float32).double()
        for fwd in (True, False):
            for per in PER:
                if per < 1:
                    if not fwd: continue
                    c = torch.zeros(E, dtype = torch.int32); c[torch.randperm(E, generator = torch.Generator().manual_seed(1))[:int(per * E)]] = 1
                else: c = counts_of(int(per))
                c = c.to(D); M = int(c.sum()); x = torch.randn(M, K if fwd else N, device = D).to(bf); ends = [0] + torch.cumsum(c, 0).tolist()
                P = torch.cat([x[ends[e]:ends[e + 1]].double() @ (W[e % 4].t() if fwd else W[e % 4]) for e in range(E) if ends[e + 1] > ends[e]])
                L = torch.randn(M, 16, device = D, dtype = torch.float64) @ torch.randn(16, P.shape[1], device = D, dtype = torch.float64); d = (L * (2e-4 * P.norm() / L.norm())).to(bf); dd = d.double()
                off = launch(f, x, p, sh, c, fwd, None); s0 = dict(o.GROUPED_ADDEND_STATS); INSIDE[0] = True; new = lambda: launch(f, x, p, sh, c, fwd, None, d); old = lambda: launch(f, x, p, sh, c, fwd, None).add_(d); a, b = new(), old(); s1 = dict(o.GROUPED_ADDEND_STATS)
                INSIDE[0] = False; now = new(); s2 = dict(o.GROUPED_ADDEND_STATS); INSIDE[0] = True
                q = lambda y: round(float(((y.double() - off.double()) * dd).sum() / dd.square().sum()), 3); e = lambda y: round(float((y.double() - P - dd).norm() / P.norm()) * 100, 4)
                k = max(2, min(40, int(10 / once(new, 2)))); z = {0: [], 1: []}
                for _ in range(3):
                    for w in (0, 1, 1, 0): z[w].append(once(new if w else old, k))
                r = dict(type = name(f), case = case, dir = "fwd" if fwd else "bwd", rows = per, share = [q(b), q(a), q((P + dd).to(bf))], table = "kernel" if s2["kernel"] > s1["kernel"] else "after", took = s1["kernel"] - s0["kernel"], err = [e(b), e(a)], ms = [round(st.median(z[0]), 4), round(st.median(z[1]), 4)], spread = round(max(z[0]) / min(z[0]), 3)); r["ratio"] = round(r["ms"][1] / r["ms"][0], 3); res.append(r)
                print("L3", *r.values(), flush = True); del P, L, x, a, b, now, off
        del p, W; torch.cuda.empty_cache()
    json.dump(res, open(OUT, "w")); print("L3 TYPE", name(f), round(time.time() - t1), "s", flush = True)
print("L3 DONE", len(res), "slower over 2%", [(r["type"], r["case"], r["dir"], r["rows"], r["ratio"]) for r in res if r["ratio"] > 1.02], "not in a kernel", sorted({(r["type"], r["dir"]) for r in res if not r["took"]}), flush = True)
