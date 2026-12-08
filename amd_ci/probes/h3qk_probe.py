#!/usr/bin/env python3
"""Probe: the MiniMax-H3 fused q/k RMSNorm + RoPE Triton kernel on ROCm (gfx1151). Observes only; judged by
criteria/h3qk.py.

States: base = main, head = main + amd_ci/patches/h3qk.diff. Both states: pytest of the H3 q/k suites, then
h3qk/qk_micro.py on the card (gate, raw launch, device check, B=2 check, per-call time and float64-oracle error at
H3-Image shapes). Head state only, after untimed fetch loads, one fresh process per arm (h3qk/arm.py), 1024^2,
Studio defaults otherwise (hosted int8 text encoder):

  a = main Auto (bf16)          b = head Auto           k = head Auto, UNSLOTH_H3_QK_ROPE_ROCM=0
  c = main explicit int8 (RDNA) d = head explicit int8  j = head explicit int8, UNSLOTH_H3_QK_ROPE_ROCM=0
  p = main Auto, batch 2 (UNSLOTH_H3_IMAGE_BATCHED=1)   q = head, same
  default order (ABBA): a1 b1 k1 k2 b2 a2 a3 b3 k3 c1 d1 j1 j2 d2 c2 p1 q1 q2 p2

Then h3qk/score.py (LPIPS / PSNR / max-abs per pair).

  python h3qk_probe.py --state head --checkout states/head --out obs_head.json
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
from i8auto_probe import arm_env, pytest as run_pytest  # noqa: E402

TOOLS = HERE / "h3qk"
TESTS = (
    "tests/test_h3_qk_rope_rocm.py",
    "tests/test_h3_qk_rope_exact.py",
    "tests/test_rocm_qk_rope_gate.py",
    "tests/test_h3_batch_native_kernels.py",
    "tests/test_h3_image_rocm_rdna_strided.py",
    "tests/test_diffusion_minimax_h3_image_speed.py",
)
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
REPO = "MiniMaxAI/MiniMax-H3-Image"
FAM = "h3q"
AUTO: dict = {"model_kind": "pipeline"}
INT8 = {"model_kind": "pipeline", "transformer_quant": "int8"}
KILL = {"UNSLOTH_H3_QK_ROPE_ROCM": "0"}
BATCHED = {"UNSLOTH_H3_IMAGE_BATCHED": "1"}
ENGAGE_KEYS = ("minimax_h3_image", "diffusion.loaded", "RDNA", "rdna", "h3_attn", "speed levers", "transformer_quant",
               "hosted", "prequant", "qk", "Traceback", "Error")
SPEC = {
    "a": ("base", AUTO, {}, False),
    "b": ("head", AUTO, {}, False),
    "k": ("head", AUTO, KILL, False),
    "c": ("base", INT8, {}, False),
    "d": ("head", INT8, {}, False),
    "j": ("head", INT8, KILL, False),
    "p": ("base", AUTO, BATCHED, True),
    "q": ("head", AUTO, BATCHED, True),
}
PAIRS = ("b1:a1,k1:a1,a2:a1,a3:a1,b2:b1,b3:b1,k2:k1,k3:k1,b1:k1,b2:a2,b3:a3,d1:c1,j1:c1,c2:c1,d2:d1,j2:j1,d2:c2,"
         "q1:p1,p2:p1,q2:q1,q2:p2")


def run_arm(tree: Path, tag: str, load: dict, gen: dict, env_extra: dict, outdir: Path, hf_home: Path,
            prompts: int, warmup: int, timeout: int = 7200) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(TOOLS / "arm.py"), "--root", str(backend), "--kind", "image",
           "--model", REPO, "--tag", f"{FAM}_{tag}", "--out", str(outdir), "--load", json.dumps(load),
           "--gen", json.dumps(gen), "--prompts", str(prompts), "--warmup", str(warmup), "--tf", "none",
           "--prof-step", "-1", "--same-seed", "0"]
    log = outdir / f"{FAM}_{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = arm_env(hf_home, env_extra), timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((outdir / f"{FAM}_{tag}" / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec["rc"] = rc
    rec["arm_seconds"] = round(time.time() - t0, 1)
    rec["tree"] = tree.name
    rec["env_extra"] = env_extra
    rec["load_args"] = load
    rec["gen_args"] = gen
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["log_tail"] = text[-4000:]
    rec["engage_lines"] = [x[:700] for x in text.splitlines() if any(k in x for k in ENGAGE_KEYS)][:300]
    for k in ("proc_load", "proc_end", "proc_dropped", "shapes", "i8_log"):
        rec.pop(k, None)
    return rec


def micro(checkout: Path, out: Path, hf_home: Path) -> dict:
    path = out.with_name(out.stem + ".micro.json")
    path.unlink(missing_ok = True)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "-u", str(TOOLS / "qk_micro.py"), "--root",
                            str(checkout / "studio" / "backend"), "--out", str(path)],
                           cwd = checkout / "studio" / "backend", capture_output = True, text = True,
                           encoding = "utf-8", errors = "replace", env = arm_env(hf_home, {}), timeout = 1800)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    try:
        rec = json.loads(path.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec.update(rc = rc, tail = tail, seconds = round(time.time() - t0, 1))
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--prompts", type = int, default = 3)
    ap.add_argument("--warmup", type = int, default = 1)
    ap.add_argument("--steps", type = int, default = 6)
    ap.add_argument("--arms", default = "a1,b1,k1,k2,b2,a2,a3,b3,k3,c1,d1,j1,j2,d2,c2,p1,q1,q2,p2")
    # untimed loads that fetch the files: tag:tree:auto|int8
    ap.add_argument("--warm", default = "W1:base:auto,W2:base:int8")
    a = ap.parse_args()
    # "none": no arms / no fetch loads (a comma alone is PowerShell's array operator)
    a.arms = "" if a.arms.strip().lower() == "none" else a.arms
    a.warm = "" if a.warm.strip().lower() == "none" else a.warm
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "platform": sys.platform,
                 "args": vars(a)}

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
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "h3qk_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    obs["micro"] = micro(checkout, out, hf_home)
    save()
    if a.state != "head" or not [t for t in a.arms.split(",") if t]:
        return 0
    trees = {"base": checkout.parent / "base", "head": checkout}
    if not (trees["base"] / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {trees['base']}"
        save()
        return 0
    arms_dir = out.parent / "h3qk_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["disk_free_gb"] = round(shutil.disk_usage(work).free / 1e9, 1)
    obs["lpips_install"] = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "lpips"],
        capture_output = True, text = True).returncode
    obs["arms"], obs["scores"] = {}, {}
    gen = {"width": 1024, "height": 1024, "steps": a.steps}

    def arm(tag, tree, load, env, prompts, warmup, batch = False):
        g = {**gen, "batch_size": 2} if batch else gen
        rec = run_arm(trees[tree], tag, load, g, env, arms_dir, hf_home, prompts, warmup)
        rec.update(side = tag.rstrip("0123456789"), family = FAM)
        obs["arms"][f"{FAM}_{tag}"] = rec
        obs["disk_free_gb_after_" + tag] = round(shutil.disk_usage(work).free / 1e9, 1)
        save()
        return rec

    for item in [x for x in a.warm.split(",") if x]:
        tag, tree, quant = item.split(":")
        arm(tag, tree, INT8 if quant == "int8" else AUTO, {}, 0, 0)
    for tag in [t for t in a.arms.split(",") if t]:
        tree, load, env, batch = SPEC[tag[0]]
        arm(tag, tree, load, env, a.prompts, a.warmup, batch)
    t0 = time.time()
    try:
        sc = subprocess.run([sys.executable, "-u", str(TOOLS / "score.py"), "--out", str(arms_dir), "--family", FAM,
                             "--ref", "a1", "--pairs", PAIRS, "--kind", "image"],
                            capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                            env = arm_env(hf_home, {}), timeout = 3600)
        obs["score_rc"], obs["score_tail"] = sc.returncode, (sc.stdout + sc.stderr)[-2000:]
    except subprocess.TimeoutExpired:
        obs["score_rc"] = "timeout"
    try:
        obs["scores"][FAM] = json.loads((arms_dir / f"scores_{FAM}.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["scores"][FAM] = {"error": repr(exc)[:300], "seconds": round(time.time() - t0, 1)}
    shutil.rmtree(hf_home / "hub", ignore_errors = True)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
