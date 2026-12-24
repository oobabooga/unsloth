#!/usr/bin/env python3
"""Probe: a vision patch embedding at new image sizes on the card, with this checkout's post-load hook if it has one."""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

_CHILD = r'''
import json, os, sys, time, types, copy
W, res = sys.argv[1:3]
import torch, torch.nn as nn
out = {"torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0), "sizes": {}}
try:
    for n, p in (("unsloth", "unsloth"), ("unsloth.kernels", "unsloth/kernels")):
        m = types.ModuleType(n); m.__path__ = [W + "/" + p]; sys.modules[n] = m
    torch.manual_seed(0)
    c = nn.Conv3d(3, 1024, (2, 16, 16), (2, 16, 16)); ref = copy.deepcopy(c).double(); c = c.to("cuda", torch.bfloat16)
    ref = ref.bfloat16().double()
    if os.path.isfile(W + "/unsloth/kernels/rocm_patch_conv.py"):
        from unsloth.kernels.rocm_patch_conv import install_patch_conv_matmul
        out["installed"] = install_patch_conv_matmul(nn.Sequential(c))
    (torch.ones(64, 64, device = "cuda") @ torch.ones(64, 64, device = "cuda")).sum().item()
    for n in (0, 64, 320, 16384):
        x = torch.randn(n, 3, 2, 16, 16).bfloat16()
        try:
            g = x.cuda(); torch.cuda.synchronize(); t = time.perf_counter()
            y = c(g); y.float().sum().backward(); torch.cuda.synchronize()
            r = {"s": round(time.perf_counter() - t, 4), "shape": list(y.shape)}
            if n in (64, 320):
                want = ref(x.double()); r["rel_err"] = float((y.double().cpu() - want).norm() / want.norm())
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}"[:200]}
        out["sizes"][str(n)] = r; print(n, r, flush = True)
    z = c.to("meta")(torch.zeros(4, 3, 2, 16, 16, device = "meta", dtype = torch.bfloat16)); out["meta_shape"] = list(z.shape)
except BaseException as e:
    out["error"] = f"{type(e).__name__}: {e}"[:400]
open(res, "w").write(json.dumps(out))
'''
ap = argparse.ArgumentParser()
for a in ("--state", "--checkout", "--out"):
    ap.add_argument(a, required = True)
ap.add_argument("--subdir", default = "."); ap.add_argument("--repeats", type = int, default = 1)
a, _ = ap.parse_known_args()
with tempfile.TemporaryDirectory() as td:
    res = Path(td) / "r.json"
    env = dict(os.environ, MIOPEN_USER_DB_PATH = td + "/db", MIOPEN_CUSTOM_CACHE_DIR = td + "/cache")
    env.pop("UNSLOTH_PATCH_EMBED_LINEAR", None)
    r = subprocess.run([sys.executable, "-c", _CHILD, str(Path(a.checkout).resolve()), str(res)], env = env, capture_output = True, text = True, timeout = 1500)
    obs = json.loads(res.read_text()) if res.is_file() else {"error": r.stderr[-800:]}
obs["state"] = a.state; obs["python"] = sys.executable
Path(a.out).write_text(json.dumps(obs, indent = 2)); print(json.dumps(obs))
