#!/usr/bin/env python3
import argparse, json, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
obs = {"r": {}}
if a.state != "head": obs["_skipped"] = ["head only"]
else:
    import torch
    def split(c):
        def f(x, W, xa, Bt):
            d = torch.mm(xa, Bt)
            for i in range(0, len(x), c): d[i:i + c].addmm_(x[i:i + c], W)
            return d
        return f
    V = {"old": lambda x, W, xa, Bt: torch.mm(x, W).addmm_(xa, Bt), "one": lambda x, W, xa, Bt: torch.mm(xa, Bt).addmm_(x, W),
         "c512": split(512), "c1024": split(1024), "c2048": split(2048)}
    for N, K in ((2048, 2048), (3072, 1024), (1024, 3072), (4096, 4096), (9728, 2560), (2560, 9728)):
        w = (torch.randn(N, K) * .02).cuda().bfloat16()
        for dgrad in (False, True):
            W, i, o = (w, N, K) if dgrad else (w.t(), K, N)
            xaB = torch.randn(16, o).cuda().bfloat16() * 1e-3
            for M in (1024, 2048, 3000, 4096, 8192):
                x = torch.randn(M, i).cuda().bfloat16(); xa = torch.randn(M, 16).cuda().bfloat16()
                ref = (x.float() @ W.float() + xa.float() @ xaB.float())
                T = {k: [] for k in V}; ks = list(V)
                for r in range(10):
                    for k in ks + ks[::-1]:
                        torch.cuda.synchronize(); t = time.perf_counter()
                        for _ in range(4): V[k](x, W, xa, xaB)
                        torch.cuda.synchronize()
                        if r > 1: T[k].append((time.perf_counter() - t) / 4 * 1e6)
                m = {k: round(sorted(v)[len(v) // 2]) for k, v in T.items()}
                e = {k: float(f"{((V[k](x, W, xa, xaB).float() - ref).norm() / ref.norm()).item():.3g}") for k in V}
                key = f"{N}x{K} {'dgrad' if dgrad else 'fwd'} M{M}"
                obs["r"][key] = dict(us=m, err=e); print(key, m, e, file=sys.stderr, flush=True)
a.out.write_text(json.dumps(obs, indent=1))
