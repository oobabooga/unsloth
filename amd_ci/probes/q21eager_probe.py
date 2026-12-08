#!/usr/bin/env python3
"""Probe: the Qwen-Image-2.1 eager fused step (q/k RMSNorm + RoPE kernel, broadcast modulation) on eager loads,
base vs head vs head with UNSLOTH_DIFFUSION_Q21_EAGER_FAST=0 (observes only; judged by criteria/q21eager_e2e.py).

Both states: tests/test_diffusion_qwenimage21_eager.py of the checkout (pytest, junit ids).
Head state only (its sibling ``base`` checkout ran first): kernel micro check (q21eager/micro.py, head tree), fetch
Qwen/Qwen-Image-2.1-Turbo (token-free), then fresh-process arms (q21eager/arm.py) at 1024^2, Studio's 8-step default:
   B   base tree, bf16 (transformer_quant none)
   H   head tree, the same
   K   head tree, the same with UNSLOTH_DIFFUSION_Q21_EAGER_FAST=0
   BI / HI / KI   the same three on explicit int8 with UNSLOTH_NATIVE_INT8_ACT=1 (RDNA W8A8), with --int8
bf16 arms run speed_mode "eager"; int8 arms run speed unset with UNSLOTH_DIFFUSION_ROCM_COMPILE=0; round 1 adds
BP / HP: bf16, speed unset, ROCm compile off (unset speed promoted to the eager tier). --mode only labels the OS.
Rounds alternate the arm order (ABBA). Then q21eager/score.py: LPIPS / PSNR of every arm vs B1, plus H vs K, K vs B.

  python q21eager_probe.py --state head --checkout states/head --out obs_head.json --mode win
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

TOOLS = HERE / "q21eager"
TESTS = ("tests/test_diffusion_qwenimage21_eager.py",)
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
REPO = "Qwen/Qwen-Image-2.1-Turbo"
IGNORE = ["*.png", "*.jpg", "*.md"]
GEN = {"width": 1024, "height": 1024}
KILL = {"UNSLOTH_DIFFUSION_Q21_EAGER_FAST": "0"}
ACT = {"UNSLOTH_NATIVE_INT8_ACT": "1"}


NOCOMPILE = {"UNSLOTH_DIFFUSION_ROCM_COMPILE": "0"}


def arms(mode: str) -> dict:
    """bf16 on the explicit eager tier; int8 W8A8 with speed unset and ROCm compile off (an unset-speed load that
    never compiles); P = bf16, speed unset, ROCm compile off (the Auto -> eager promotion), round 1 only."""
    eager = {"speed_mode": "eager"}
    dense = {"model_kind": "pipeline", "transformer_quant": "none", **eager}
    int8 = {"model_kind": "pipeline", "transformer_quant": "int8"}
    auto = {"model_kind": "pipeline", "transformer_quant": "none"}
    return {"B": ("base", dense, {}), "H": ("head", dense, {}), "K": ("head", dense, KILL),
            "BI": ("base", int8, {**ACT, **NOCOMPILE}), "HI": ("head", int8, {**ACT, **NOCOMPILE}),
            "KI": ("head", int8, {**ACT, **NOCOMPILE, **KILL}),
            "BP": ("base", auto, NOCOMPILE), "HP": ("head", auto, NOCOMPILE)}


def run_arm(tree: Path, tag: str, load: dict, env_extra: dict, outdir: Path, hf_home: Path, prompts: int,
            warmup: int, timeout: int = 5400) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(TOOLS / "arm.py"), "--root", str(backend), "--kind", "image",
           "--model", REPO, "--tag", f"q21_{tag}", "--out", str(outdir), "--load", json.dumps(load),
           "--gen", json.dumps(GEN), "--prompts", str(prompts), "--warmup", str(warmup), "--tf", "none"]
    log = outdir / f"q21_{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = arm_env(hf_home, env_extra), timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((outdir / f"q21_{tag}" / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec["rc"] = rc
    rec["arm_seconds"] = round(time.time() - t0, 1)
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["log_tail"] = text[-3000:]
    rec["key_lines"] = [x[:600] for x in text.splitlines()
                        if any(k in x for k in ("q21_eager", "diffusion.speed", "eager-patch", "native_quant",
                                                "transformer_quant", "W8A8", "rocm_compile"))][:200]
    for k in ("proc_load", "proc_end", "shapes"):
        rec.pop(k, None)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--mode", choices = ("win", "lnx"), default = "win")
    ap.add_argument("--rounds", type = int, default = 3)
    ap.add_argument("--prompts", type = int, default = 2)
    ap.add_argument("--warmup", type = int, default = 1)
    ap.add_argument("--int8", type = int, default = 1)
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "platform": sys.platform,
                 "mode": a.mode, "rounds": a.rounds}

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
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "q21eager_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    arms_dir = out.parent / "q21eager_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    micro = arms_dir / "micro.json"
    try:
        r = subprocess.run([sys.executable, "-u", str(TOOLS / "micro.py"), "--root",
                            str(trees["head"] / "studio" / "backend"), "--out", str(micro)],
                           capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           env = arm_env(hf_home, {}), timeout = 1800)
        obs["micro_rc"] = r.returncode
        obs["micro_tail"] = (r.stdout + r.stderr)[-1500:]
        obs["micro"] = json.loads(micro.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["micro"] = {"error": repr(exc)[:300]}
    try:
        e2e = arms_dir / "e2e.json"
        r = subprocess.run([sys.executable, "-u", str(TOOLS / "cuda_e2e.py"), "--root",
                            str(trees["head"] / "studio" / "backend"), "--out", str(e2e), "--dtype", "bfloat16"],
                           capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           env = arm_env(hf_home, {}), timeout = 1800)
        obs["e2e_tail"] = (r.stdout + r.stderr)[-1500:]
        obs["e2e"] = json.loads(e2e.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["e2e"] = {"error": repr(exc)[:300]}
    save()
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
    table = arms(a.mode)
    sides = ["B", "H", "K"] + (["BI", "HI", "KI"] if a.int8 else [])
    # throwaway arm first: the job's first process pays one-off disk caches; with int8 it also fetches that file
    for wtag, side in (("W", "B"),) + ((("WI", "BI"),) if a.int8 else ()):
        tree, load, env = table[side]
        rec = run_arm(trees[tree], wtag, load, env, arms_dir, hf_home, prompts = 0, warmup = 1)
        rec.update(side = "W", round = 0)
        obs["arms"][wtag] = rec
        save()
    for r in range(a.rounds):
        order = sides if r % 2 == 0 else list(reversed(sides))
        if r == 0:
            order = order + ["BP", "HP"]
        for side in order:
            tree, load, env = table[side]
            tag = f"{side}{r + 1}"
            rec = run_arm(trees[tree], tag, load, env, arms_dir, hf_home, prompts = a.prompts, warmup = a.warmup)
            rec.update(side = side, round = r + 1)
            obs["arms"][tag] = rec
            save()
    pairs = "H1:K1,K1:B1,H1:B1,B2:B1,H2:H1,HI1:KI1,KI1:BI1,HI1:BI1,BI2:BI1,HP1:BP1,HP1:H1,BP1:B1"
    t0 = time.time()
    try:
        sc = subprocess.run([sys.executable, "-u", str(TOOLS / "score.py"), "--out", str(arms_dir), "--family",
                             "q21", "--ref", "B1", "--pairs", pairs, "--kind", "image"],
                            capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                            env = arm_env(hf_home, {}), timeout = 3600)
        obs["score_rc"] = sc.returncode
        obs["score_tail"] = (sc.stdout + sc.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        obs["score_rc"] = "timeout"
    obs["score_seconds"] = round(time.time() - t0, 1)
    try:
        obs["scores"] = json.loads((arms_dir / "scores_q21.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["scores"] = {"error": repr(exc)[:300]}
    save()
    shutil.rmtree(hf_home / "hub", ignore_errors = True)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
