#!/usr/bin/env python3
"""Seconds of the move after an out-of-memory decode, plain and checked, 12.3 GB in tensors of a video model's sizes; and a planted fault on each way."""
import argparse, json, os, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "moves": []}
save = lambda: out.write_text(json.dumps(r, indent = 1))
if a.state != "head": save(); sys.exit(0)
sys.path.insert(0, str(Path(a.checkout).resolve() / "studio/backend"))
import torch
from core.inference import diffusion_checked_move as M, diffusion_vae_oom as O
dev = torch.device("cuda", 0); r["wanted_by_default"] = M.wanted(dev); sizes = [37 << 20] * 235 + [(1 << 20) + 4096 * (i % 300) for i in range(2400)] + [4096 + 64 * (i % 50) for i in range(1500)]
m = torch.nn.Module(); [m.register_parameter(f"p{i}", torch.nn.Parameter(torch.randint(0, 256, (n,), dtype = torch.uint8, device = dev), requires_grad = False)) for i, n in enumerate(sizes)]; r["gib"] = round(sum(sizes) / 2**30, 2); r["tensors"] = len(sizes); ref = [M.page_sums(q.data) for q in m.parameters()]
def sync(): torch.cuda.synchronize(); torch.cuda.empty_cache()
def right(): return all(torch.equal(M.page_sums(q.data), s) for q, s in zip(m.parameters(), ref))
for k in range(6):
    for arm in (("0", "1") if k % 2 else ("1", "0")):
        os.environ[M.CHECK_ENV] = arm; sync(); t = time.time(); O._to_host(m); sync(); u = time.time(); O._return_to(m, dev); sync(); w = time.time(); r["moves"].append({"checked": arm == "1", "out_s": round(u - t, 2), "back_s": round(w - u, 2), "right": right()}); print(r["moves"][-1], flush = True); save()
real = M._copy; n = [0]; c = [0]; again = M._copy_again; os.environ[M.CHECK_ENV] = "1"
def bad(t, d):
    n[0] += 1; x = real(t, d)
    if n[0] in (5, len(sizes) + 9): x.view(-1)[8192:12288] ^= 255
    return x
def count(t, d): c[0] += 1; return again(t, d)
M._copy = bad; M._copy_again = count; O._to_host(m); O._return_to(m, dev); r["planted"] = {"copied_again": c[0], "right": right()}; print(r["planted"], flush = True); save()
