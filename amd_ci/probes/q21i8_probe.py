#!/usr/bin/env python3
"""Probe: is the Qwen-Image-2.1 eager fused q/k step (#22208) an accuracy regression under Studio's INT8 attention?
Observes only; judged by criteria/q21i8_e2e.py (diagnostic).

Both states: the eager-step test file (pytest) and q21i8/kcheck.py (the kernel against the norm + RoPE pair it stands
in for, and against fp64, with the stock and the eager tier's RMSNorm forward).
Head state only (its sibling ``base`` checkout = main ran first): fetch Qwen/Qwen-Image-2.1-Turbo (token-free), then
fresh-process arms (q21i8/arm.py), bf16, speed_mode "eager", Studio's 8-step default, 6 prompts x 1 seed per cell:
   R1   base, kill switch, INT8 attention off, fp32 q/k norm + RoPE + attention (q21i8/refproc.py): the reference
   A1   base (main), step on, INT8 attention at Studio's default (auto)
   B1   base, step off (UNSLOTH_DIFFUSION_Q21_EAGER_FAST=0), INT8 auto
   F1   head (main + fix), step on, INT8 auto
   DN1  base, step on, INT8 off        DF1  base, step off, INT8 off        FN1  head, step on, INT8 off
   B2 / A2  A/A repeats of B1 / A1 (fresh processes)
Then q21i8/score.py per cell: LPIPS / PSNR of every arm vs R1, plus the listed pairs.

  python q21i8_probe.py --state head --checkout states/head --out obs_head.json --cells c1536,c1024
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from i8auto_probe import arm_env, fetch, pytest as run_pytest  # noqa: E402

TOOLS = HERE / "q21i8"
TESTS = ("tests/test_diffusion_qwenimage21_eager.py",)
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
REPO = "Qwen/Qwen-Image-2.1-Turbo"
IGNORE = ["*.png", "*.jpg", "*.md"]
KILL = {"UNSLOTH_DIFFUSION_Q21_EAGER_FAST": "0"}
I8_OFF = {"UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL": "0"}
LOAD = {"model_kind": "pipeline", "transformer_quant": "none", "speed_mode": "eager"}
# side -> (tree, env)
ARMS = {
    "R1": ("base", {**KILL, **I8_OFF, "Q21REF_FP32": "1"}),
    "A1": ("base", {}),
    "B1": ("base", dict(KILL)),
    "F1": ("head", {}),
    "DN1": ("base", dict(I8_OFF)),
    "DF1": ("base", {**KILL, **I8_OFF}),
    "FN1": ("head", dict(I8_OFF)),
    "B2": ("base", dict(KILL)),
    "A2": ("base", {}),
}
CELLS = {"c1536": {"width": 1536, "height": 1536}, "c1024": {"width": 1024, "height": 1024}}
PAIRS = "A1:B1,F1:B1,F1:A1,B2:B1,A2:A1,DN1:DF1,FN1:DF1,FN1:DN1,A1:DN1,B1:DF1"


def run_arm(tree: Path, tag: str, gen: dict, env_extra: dict, outdir: Path, hf_home: Path, prompts: int,
            timeout: int = 7200) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(TOOLS / "arm.py"), "--root", str(backend), "--kind", "image",
           "--model", REPO, "--tag", tag, "--out", str(outdir), "--load", json.dumps(LOAD),
           "--gen", json.dumps(gen), "--prompts", str(prompts), "--warmup", "0", "--tf", "none"]
    log = outdir / f"{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = arm_env(hf_home, env_extra), timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((outdir / tag / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec["rc"] = rc
    rec["arm_seconds"] = round(time.time() - t0, 1)
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["log_tail"] = text[-3000:]
    for k in ("proc_load", "proc_end", "shapes", "i8_log"):
        rec.pop(k, None)
    return rec


def kcheck(tree: Path, out: Path, hf_home: Path) -> dict:
    dst = out.parent / f"kcheck_{out.stem}.json"
    try:
        r = subprocess.run([sys.executable, "-u", str(TOOLS / "kcheck.py"), "--root", str(tree / "studio" / "backend"),
                            "--out", str(dst)], cwd = tree / "studio" / "backend", capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", env = arm_env(hf_home, {}), timeout = 1200)
        res = json.loads(dst.read_text(encoding = "utf-8"))
        res["rc"] = r.returncode
        res["tail"] = (r.stdout + r.stderr)[-1500:]
        return res
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": repr(exc)[:300]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--cells", default = "c1536,c1024")
    ap.add_argument("--prompts", type = int, default = 6)
    ap.add_argument("--arms", default = ",".join(ARMS))
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    cells = [c for c in a.cells.split(",") if c in CELLS]
    sides = [s for s in a.arms.split(",") if s in ARMS]
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "platform": sys.platform,
                 "cells": cells, "sides": sides}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        import torch
        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if obs["gpu"] else None
        import triton
        obs["triton"] = triton.__version__
    except Exception as exc:  # noqa: BLE001
        obs["env_error"] = repr(exc)[:500]
    try:
        obs["rev"] = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output = True,
                                    text = True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    import i8auto_probe
    i8auto_probe.TESTS = TESTS
    obs["pytest"] = run_pytest(checkout, sys.executable, out)
    save()
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "q21i8_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    obs["kcheck"] = kcheck(checkout, out, hf_home)
    save()
    if a.state != "head":
        return 0
    trees = {"base": checkout.parent / "base", "head": checkout}
    if not (trees["base"] / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {trees['base']}"
        save()
        return 0
    arms_dir = out.parent / "q21i8_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["lpips_install"] = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "lpips"],
        capture_output = True, text = True).returncode
    obs["fetch"] = []
    got = fetch(REPO, IGNORE, hf_home, obs["fetch"])
    obs["arms"] = {}
    save()
    if got["rc"] != 0:
        obs["driver_error"] = "fetch failed"
        save()
        return 0
    obs["scores"] = {}
    for cell in cells:
        for side in sides:
            tree, env = ARMS[side]
            tag = f"{cell}_{side}"
            rec = run_arm(trees[tree], tag, CELLS[cell], env, arms_dir, hf_home, a.prompts)
            rec.update(cell = cell, side = side, tree = tree)
            obs["arms"][tag] = rec
            save()
        try:
            sc = subprocess.run([sys.executable, "-u", str(TOOLS / "score.py"), "--out", str(arms_dir), "--family",
                                 cell, "--ref", "R1", "--pairs", PAIRS, "--kind", "image"],
                                capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                                env = arm_env(hf_home, {}), timeout = 3600)
            obs.setdefault("score_rc", {})[cell] = sc.returncode
            obs.setdefault("score_tail", {})[cell] = (sc.stdout + sc.stderr)[-1500:]
            obs["scores"][cell] = json.loads((arms_dir / f"scores_{cell}.json").read_text(encoding = "utf-8"))
        except Exception as exc:  # noqa: BLE001
            obs["scores"][cell] = {"error": repr(exc)[:300]}
        save()
    shutil.rmtree(hf_home / "hub", ignore_errors = True)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
