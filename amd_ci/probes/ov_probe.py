#!/usr/bin/env python3
"""Runs the long-row scoring cells of one checkout and records every result line. Observes only."""
import argparse, json, os, re, subprocess, sys, time
import concurrent.futures as cf
from pathlib import Path
ap = argparse.ArgumentParser()
for a in ("--state", "--checkout", "--out"): ap.add_argument(a, required=True)
a = ap.parse_args(); H = Path(__file__).resolve().parent; W = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "ov"; W.mkdir(exist_ok=True)
R = W / a.state; R.mkdir(exist_ok=True); tree = str(Path(a.checkout).resolve())
obs = {"state": a.state, "cells": {}, "errors": {}}
OV = {"old": ["trl==0.24.0", "transformers==4.57.6", "tokenizers==0.22.2", "huggingface-hub==0.36.2"],
      "new": ["trl==1.20.0", "transformers==5.27.1", "tokenizers==0.23.1", "huggingface-hub>=2.4,<3", "httpx2", "kernels==0.19.1", "tomlkit"]}
def install(d, pk):
    import shutil
    base = getattr(sys, "_base_executable", None) or sys.executable
    uvs = [shutil.which("uv"), *(str(q / "bin/uv") for q in Path(sys.executable).parents[1:4]), str(Path.home() / ".local/bin/uv")]
    tries = [[u, "pip", "install", "--python", sys.executable] for u in uvs if u and Path(u).is_file()]
    tries += [[x, "-m", "pip", "install", "--break-system-packages"] for x in (sys.executable, os.path.realpath(sys.executable), base)]
    pv = W / "pipvenv"
    if not pv.is_dir(): subprocess.run([base, "-m", "venv", str(pv)], capture_output=True)
    if (pv / "bin/python").exists(): tries.append([str(pv / "bin/python"), "-m", "pip", "install"])
    log = ""
    for t in tries:
        r = subprocess.run([*t, "--no-deps", "--target", str(d), *pk], capture_output=True, text=True)
        if r.returncode == 0: print("overlay", d.name, "by", t[0], flush=True); return ""
        log += f"{t[:3]}: {r.stderr[-300:]}\n"
    return log
for k, pk in OV.items():
    d = W / k
    if not (d / "trl").is_dir():
        e = install(d, pk)
        if e: print("OVERLAY FAILED", e, flush=True); raise SystemExit(5)
SM = "model=HuggingFaceTB/SmolLM2-135M-Instruct"; cells = []
for kind, b in (("grpo", "0.0"), ("grpo", "0.04"), ("rloo", "0.0")):
    for m in (512, 160): cells.append((f"step_{kind}{b}_{m}", "old", "step.py", [tree, kind, str(m), b, str(R / f"{kind}{b}_{m}.pt"), SM, "prompt=127", "comp=64", "noamp=1"]))
if a.state != "merge":
    for o in ("old", "new"): cells.append((f"{o}_reward", o, "sib.py", [tree, "reward", str(R / f"{o}_rw.json")]))
    for k in ("dpo", "xpo", "kto", "bco"): cells.append((f"old_{k}", "old", "sib.py", [tree, k, str(R / f"aa_{k}.json"), "aa=1"]))
def run(c, **more):
    tag, ov, script, args = c; t = time.time(); d = R / ("cwd_" + tag); d.mkdir(exist_ok=True)
    env = dict(os.environ); rest = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{W / ov}:{rest}" if args[0] == "stock" else f"{tree}:{W / ov}:{rest}"
    env.update(OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1", UNSLOTH_COMPILE_LOCATION=str(d / "cc"), **more)
    try: r = subprocess.run([sys.executable, str(H / script), *args], env=env, cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600); txt, rc = r.stdout, r.returncode
    except subprocess.TimeoutExpired as e: txt, rc = str(e.stdout)[-3000:], "timeout"
    lines = re.findall(r"(?:CASE|RESULT) .*", txt)
    obs["cells"][tag] = dict(rc=rc, secs=round(time.time() - t), lines=lines, warned="We shall truncate it ourselves" in txt, notice="They are scored whole" in txt)
    if not lines or rc: obs["errors"][tag] = txt[-1500:] if "reward" not in tag else "\n".join(l for l in txt.splitlines() if "frame #" not in l)[-5000:]
    print(a.state, tag, rc, *[l[:700] for l in lines], sep="\n   ", flush=True)
with cf.ThreadPoolExecutor(3) as ex: list(ex.map(run, cells))
pts = [str(R / f"{k}_{m}.pt") for k in ("grpo0.0", "grpo0.04", "rloo0.0") for m in (512, 160)]
run(("stock_cpu", "old", "stock.py", ["stock", *pts]), OV_CPU="1")
run(("stock_gpu", "old", "stock.py", ["stock", *pts]))
import torch
obs["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(obs, indent=1))
