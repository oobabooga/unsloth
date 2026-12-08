#!/usr/bin/env python3
"""Probe: Qwen-Image-2.1 chunked ROCm attention and bounded math attention running the active QKV prologue (the
eager fused q/k RMSNorm + RoPE step), base vs head (observes only; judged by criteria/q21mc_e2e.py).

Both states: the chunked / math / prologue-path test files of the checkout (pytest, junit ids).
Head state only (its sibling ``base`` checkout ran first): fetch Qwen/Qwen-Image-2.1-Turbo (token-free), then
fresh-process arms (q21mc/arm.py), bf16, speed_mode "eager", Studio's 8-step default, one cell at a time:
   c1536  1536^2, ROCm query chunks          B base, H head, K head + UNSLOTH_DIFFUSION_Q21_EAGER_FAST=0 (round 1)
   c2048  2048^2, ROCm query chunks          B, H
   m1024  1024^2, SDPA math only (fused SDPA switched off before load, as Studio's ROCm guard does when the fused
          kernels fail), bounded math attention   B, H, K (round 1)
Rounds alternate the arm order (ABBA). Then q21mc/score.py per cell: LPIPS / PSNR of every arm vs B1.

  python q21mc_probe.py --state head --checkout states/head --out obs_head.json --cells c1536,c2048,m1024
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

TOOLS = HERE / "q21mc"
TESTS = (
    "tests/test_diffusion_qwenimage21_prologue_paths.py",
    "tests/test_diffusion_qwenimage21_rocm.py",
    "tests/test_diffusion_qwenimage21_math.py",
)
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
REPO = "Qwen/Qwen-Image-2.1-Turbo"
IGNORE = ["*.png", "*.jpg", "*.md"]
KILL = {"UNSLOTH_DIFFUSION_Q21_EAGER_FAST": "0"}
LOAD = {"model_kind": "pipeline", "transformer_quant": "none", "speed_mode": "eager"}
CELLS = {
    "c1536": {"gen": {"width": 1536, "height": 1536}, "env": {}, "prompts": 2, "kill": True},
    "c2048": {"gen": {"width": 2048, "height": 2048}, "env": {}, "prompts": 1, "kill": False},
    "m1024": {"gen": {"width": 1024, "height": 1024}, "env": {"Q21MC_MATH_ONLY": "1"}, "prompts": 2, "kill": True},
    # native attention requested with only SDPA math left: Studio's bounded math processor
    "m1024n": {"gen": {"width": 1024, "height": 1024}, "env": {"Q21MC_MATH_ONLY": "1"}, "prompts": 2, "kill": True,
               "load": {"attention_backend": "native"}},
    # the processor classes were built by an earlier load in the same process, before the eager step installed
    "c1536p": {"gen": {"width": 1536, "height": 1536}, "env": {"Q21MC_PREBUILD": "1"}, "prompts": 2, "kill": True},
}


def run_arm(tree: Path, tag: str, gen: dict, env_extra: dict, outdir: Path, hf_home: Path, prompts: int,
            warmup: int, timeout: int = 5400, load: dict = None) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(TOOLS / "arm.py"), "--root", str(backend), "--kind", "image",
           "--model", REPO, "--tag", tag, "--out", str(outdir), "--load", json.dumps({**LOAD, **(load or {})}),
           "--gen", json.dumps(gen), "--prompts", str(prompts), "--warmup", str(warmup), "--tf", "none"]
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
    rec["key_lines"] = [x[:600] for x in text.splitlines()
                        if any(k in x for k in ("q21_eager", "diffusion.speed", "qwenimage21", "math_only",
                                                "ROCm SDPA", "diffusion.attention"))][:200]
    for k in ("proc_load", "proc_end", "shapes", "i8_log"):
        rec.pop(k, None)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--cells", default = "c1536,c2048,m1024")
    ap.add_argument("--rounds", type = int, default = 3)
    ap.add_argument("--warmup", type = int, default = 1)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    cells = [c for c in a.cells.split(",") if c in CELLS]
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "platform": sys.platform,
                 "cells": cells, "rounds": a.rounds}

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
    if a.state != "head":
        return 0
    trees = {"base": checkout.parent / "base", "head": checkout}
    if not (trees["base"] / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {trees['base']}"
        save()
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "q21mc_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    arms_dir = out.parent / "q21mc_arms"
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
    # throwaway arm first: the job's first process pays one-off disk caches
    rec = run_arm(trees["base"], "warm_W0", {"width": 1024, "height": 1024}, {}, arms_dir, hf_home, 0, 1)
    rec.update(cell = "warm", side = "W", round = 0)
    obs["arms"]["warm_W0"] = rec
    save()
    obs["scores"] = {}
    for cell in cells:
        cfg = CELLS[cell]
        for r in range(a.rounds):
            sides = ["B", "H"] + (["K"] if cfg["kill"] and r == 0 else [])
            order = sides if r % 2 == 0 else list(reversed(sides))
            for side in order:
                tree = "base" if side == "B" else "head"
                env = {**cfg["env"], **(KILL if side == "K" else {})}
                tag = f"{cell}_{side}{r + 1}"
                rec = run_arm(trees[tree], tag, cfg["gen"], env, arms_dir, hf_home, cfg["prompts"], a.warmup,
                              load = cfg.get("load"))
                rec.update(cell = cell, side = side, round = r + 1)
                obs["arms"][tag] = rec
                save()
        pairs = "H1:B1,K1:B1,B2:B1,H2:H1,B3:B1,H3:H1"
        try:
            sc = subprocess.run([sys.executable, "-u", str(TOOLS / "score.py"), "--out", str(arms_dir), "--family",
                                 cell, "--ref", "B1", "--pairs", pairs, "--kind", "image"],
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
