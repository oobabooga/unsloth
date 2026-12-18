#!/usr/bin/env python3
"""Probe (R6): does Auto Qwen-Image-2.1-Turbo on gfx1151 read the hosted INT8-ConvRot DiT (head) instead of fetching
the dense DiT shards and building W8A8 at load (base)? Observes only; judged by criteria/r6_hosted.py.

Both states: the hosted-int8 unit tests. Head state only (its sibling ``base`` checkout ran first), fresh process per
arm (r6q21/arm.py), Studio's defaults (Auto: no transformer_quant), 1024^2, PROMPTS prompts:
   Bc  base, empty HF cache A   (cold: download + load)      Hc  head, empty HF cache B (cold)
   Bw  base, warm cache A                                     Hw  head, warm cache B
   Hk  head, UNSLOTH_ROCM_IMAGE_HOSTED_INT8_AUTO=0, warm cache A (kill switch: base behaviour)
Records per arm: load seconds, bytes the cache grew by, engagement log lines. Then LPIPS / PSNR pairs.

  python r6_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from i8auto_probe import arm_env, pytest as run_pytest  # noqa: E402

TOOLS = HERE / "r6q21"
TESTS = ("tests/test_diffusion_rocm_hosted_int8.py", "tests/test_diffusion_rocm_auto_qwen21_seed.py")
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
REPO = "Qwen/Qwen-Image-2.1-Turbo"
KILL = {"UNSLOTH_ROCM_IMAGE_HOSTED_INT8_AUTO": "0"}
LOAD = {"model_kind": "pipeline"}
GEN = {"width": 1024, "height": 1024}
# side -> (tree, cache, env)
ARMS = {
    "Bc": ("base", "A", {}),
    "Hc": ("head", "B", {}),
    "Bw": ("base", "A", {}),
    "Hw": ("head", "B", {}),
    "Hk": ("head", "A", dict(KILL)),
}
PAIRS = "Hc:Bc,Hw:Bw,Bw:Bc,Hw:Hc,Hk:Bw"
MARKS = {
    "hosted_auto": re.compile(r"reads the hosted int8 ConvRot checkpoint as native W8A8 Linears"),
    "hosted_auto_pick": re.compile(r"AUTO's int8 W8A8 pick"),
    "hosted_plan_failed": re.compile(r"rocm_hosted_int8_plan_failed"),
    "convrot_lines": re.compile(r"ConvRot|convrot|W8A8|w8a8", re.I),
    "traceback": re.compile(r"Traceback"),
}


def du(p: Path) -> int:
    tot = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                fp = os.path.join(root, f)
                if not os.path.islink(fp):
                    tot += os.path.getsize(fp)
            except OSError:
                pass
    return tot


def run_arm(tree: Path, tag: str, env_extra: dict, outdir: Path, hf_home: Path, prompts: int,
            timeout: int = 7200) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(TOOLS / "arm.py"), "--root", str(backend), "--kind", "image",
           "--model", REPO, "--tag", tag, "--out", str(outdir), "--load", json.dumps(LOAD),
           "--gen", json.dumps(GEN), "--prompts", str(prompts), "--warmup", "0", "--tf", "none"]
    log = outdir / f"{tag}.log"
    b0 = du(hf_home)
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
    rec["cache_grew_bytes"] = du(hf_home) - b0
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["marks"] = {k: len(rx.findall(text)) for k, rx in MARKS.items()}
    rec["mark_lines"] = [ln[-300:] for ln in text.splitlines()
                         if MARKS["convrot_lines"].search(ln) or "denoiser_prequant" in ln][:40]
    rec["log_tail"] = text[-3000:]
    for k in ("proc_load", "proc_end", "shapes", "i8_log"):
        rec.pop(k, None)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--prompts", type = int, default = 3)
    ap.add_argument("--arms", default = ",".join(ARMS))
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    sides = [s for s in a.arms.split(",") if s in ARMS]
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "platform": sys.platform,
                 "sides": sides, "prompts": a.prompts}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        import torch
        obs["torch"] = torch.__version__
        obs["hip"] = getattr(torch.version, "hip", None)
        obs["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if obs["gpu"] else None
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
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "r6_work"
    caches = {"A": work / "hfA", "B": work / "hfB"}
    for c in caches.values():
        shutil.rmtree(c, ignore_errors = True)
        c.mkdir(parents = True, exist_ok = True)
    try:
        obs["disk_free_gib"] = round(shutil.disk_usage(work).free / 2**30, 1)
    except Exception:  # noqa: BLE001
        pass
    arms_dir = out.parent / "r6_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["lpips_install"] = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "lpips"],
        capture_output = True, text = True).returncode
    obs["arms"] = {}
    save()
    for side in sides:
        tree, cache, env = ARMS[side]
        tag = f"q_{side}"
        rec = run_arm(trees[tree], tag, env, arms_dir, caches[cache], a.prompts)
        rec.update(side = side, tree = tree, cache = cache)
        obs["arms"][tag] = rec
        save()
    try:
        sc = subprocess.run([sys.executable, "-u", str(TOOLS / "score.py"), "--out", str(arms_dir), "--family", "q",
                             "--ref", "Bw", "--pairs", PAIRS, "--kind", "image"],
                            capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                            env = arm_env(caches["A"], {}), timeout = 3600)
        obs["score_rc"] = sc.returncode
        obs["score_tail"] = (sc.stdout + sc.stderr)[-1500:]
        obs["scores"] = json.loads((arms_dir / "scores_q.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["scores"] = {"error": repr(exc)[:300]}
    for c in caches.values():
        shutil.rmtree(c, ignore_errors = True)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
