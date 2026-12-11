#!/usr/bin/env python3
"""Probe: small end-to-end training smokes on gfx1151, base vs head of BOTH unsloth and unsloth-zoo.

The state's unsloth checkout comes first on PYTHONPATH (differential.py); this probe clones unsloth-zoo at the
matching commit (--zoo-base / --zoo-head) and puts it on PYTHONPATH after the checkout, ahead of site-packages.
Cells (each a fresh process): QLoRA 4-bit with offload_layers='auto' (paged_adamw_8bit), the same with a
max_memory cap so layers go to host RAM, an int offload_layers=4 arm that always swaps, and a GGUF LoRA with
offload_layers='auto'. Observes only; writes JSON to --out."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--timeout", type = int, default = 2400)
ap.add_argument("--steps", type = int, default = 8)
ap.add_argument("--zoo-base", required = True)
ap.add_argument("--zoo-head", required = True)
ap.add_argument("--cells", default = "qlora_auto,qlora_auto_cap,qlora_int4,gguf_auto")
a = ap.parse_args()
ck = str(Path(a.checkout).resolve())
obs = {"state": a.state, "checkout": ck, "cells": {}}
if a.state not in ("base", "head"):
    obs["_skipped"] = True
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    sys.exit(0)
zsha = a.zoo_base if a.state == "base" else a.zoo_head
zdir = Path(tempfile.gettempdir()) / f"am9_zoo_{a.state}"
obs["zoo_dir"] = str(zdir.resolve())
try:
    if not (zdir / ".git").is_dir():
        subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth-zoo.git", str(zdir)], check = True,
                       timeout = 900)
    subprocess.run(["git", "-C", str(zdir), "fetch", "-q", "origin", zsha], timeout = 600)
    subprocess.run(["git", "-C", str(zdir), "checkout", "-q", "--detach", zsha], check = True, timeout = 300)
    obs["zoo_sha"] = subprocess.run(["git", "-C", str(zdir), "rev-parse", "HEAD"], capture_output = True, text = True).stdout.strip()
except Exception as e:
    obs["error"] = f"zoo checkout failed: {e!r}"[:500]
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    sys.exit(0)
for pkg in ("gguf",):
    r = subprocess.run([a.python, "-c", f"import {pkg}"], capture_output = True)
    if r.returncode != 0:
        subprocess.run([a.python, "-m", "pip", "install", "-q", pkg], timeout = 600)
pp = [p for p in (os.environ.get("PYTHONPATH") or "").split(os.pathsep) if p]
if ck not in pp:
    pp = [ck] + pp
pp.append(str(zdir))
env = dict(os.environ, PYTHONPATH = os.pathsep.join(pp), UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1",
           PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", HF_HUB_DISABLE_TELEMETRY = "1", UNSLOTH_ENABLE_LOGGING = "1")
for k in ("UNSLOTH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE", "UNSLOTH_BLOCK_COMPILE", "PYTEST_ADDOPTS"):
    env.pop(k, None)
env["HF_HOME"] = str(Path(tempfile.gettempdir()) / "am9_hf")
for cell in [c for c in a.cells.split(",") if c]:
    work = Path(tempfile.mkdtemp(prefix = f"am9_{a.state}_{cell}_"))
    out = work / "cell.json"
    cenv = dict(env, UNSLOTH_COMPILE_LOCATION = str(work / "ucache"), TORCHINDUCTOR_CACHE_DIR = str(work / "inductor"),
                TRITON_CACHE_DIR = str(work / "triton"))
    try:
        p = subprocess.run([a.python, "-u", str(HERE / "am9_e2e_cell.py"), "--out", str(out), "--steps", str(a.steps),
                            "--cell", cell], env = cenv, cwd = work, capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", timeout = a.timeout)
        c = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {"stage": "no_output"}
        c["rc"] = p.returncode
        log = (p.stdout or "") + "\n" + (p.stderr or "")
        c["offload_lines"] = [ln.strip()[:400] for ln in log.splitlines() if "offload_layers" in ln or "host RAM" in ln
                              or "promot" in ln.lower()][:30]
        c["stdout_tail"] = (p.stdout or "")[-2500:]
        c["stderr_tail"] = (p.stderr or "")[-2500:]
    except subprocess.TimeoutExpired:
        c = {"stage": "timeout"}
    obs["cells"][cell] = c
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
