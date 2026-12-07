#!/usr/bin/env python3
"""MU2 diagnostic: does unsloth's Muon (optim="muon" via build_training_args) train on gfx1151, vs adamw_8bit.
Per state: a bitsandbytes 4-bit smoke; then one process per cell (muon lr 2.5e-4, adamw_8bit lr 5e-5), QLoRA if the
smoke passed else 16-bit LoRA. The merge state is recorded as skipped (regression mode compares base vs head).
Observes only; JSON via --out."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); a.out = a.out.resolve()
ck = str(Path(a.checkout).resolve())
env = dict(os.environ, PYTHONPATH = os.pathsep.join([ck] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])),
           UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", OMP_NUM_THREADS = "8")
obs = {"state": a.state, "checkout": ck, "cells": {}}
def dump(): a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
if a.state not in ("base", "head"):
    obs["_skipped"] = ["training"]; dump(); sys.exit(0)
work = Path(tempfile.mkdtemp(prefix = f"mu2_{a.state}_"))
env["UNSLOTH_COMPILE_LOCATION"] = str(work / "ucache")
BNB = r'''
import json, torch, bitsandbytes as bnb
r = {"bnb": bnb.__version__}
try:
    l = bnb.nn.Linear4bit(64, 64, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
    x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = l(x); y.float().sum().backward(); torch.cuda.synchronize()
    r["ok"] = bool(torch.isfinite(y).all().item() and torch.isfinite(x.grad).all().item())
except Exception as e:
    r["ok"] = False; r["error"] = repr(e)[:500]
print("BNB " + json.dumps(r))
'''
try:
    p = subprocess.run([a.python, "-c", BNB], env = env, cwd = work, capture_output = True, text = True, timeout = 600)
    line = [l for l in p.stdout.splitlines() if l.startswith("BNB ")]
    obs["bnb"] = json.loads(line[-1][4:]) if line else {"ok": False, "rc": p.returncode, "stderr": p.stderr[-1500:]}
except Exception as e:
    obs["bnb"] = {"ok": False, "error": repr(e)}
lora16 = not obs["bnb"].get("ok")
obs["lora16"] = lora16; dump()
for tag, optim, lr in (("muon", "muon", "2.5e-4"), ("adamw_8bit", "adamw_8bit", "5e-5")):
    cj = work / f"{tag}.json"
    cmd = [a.python, "-u", str(HERE / "mu2_muon_cell.py"), "--out", str(cj), "--optim", optim, "--lr", lr] + (["--lora16"] if lora16 else [])
    try:
        p = subprocess.run(cmd, env = env, cwd = work, capture_output = True, text = True, timeout = a.timeout)
        rc, err = p.returncode, (p.stderr or "")[-3000:]
    except subprocess.TimeoutExpired:
        rc, err = "timeout", ""
    c = json.loads(cj.read_text(encoding = "utf-8")) if cj.exists() else {"stage": "no_output"}
    c["rc"], c["stderr_tail"] = rc, err
    obs["cells"][tag] = c; dump()
dump()
