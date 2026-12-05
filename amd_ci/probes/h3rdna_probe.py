#!/usr/bin/env python3
"""Probe: MiniMax-H3-Image int8 on the RDNA W8A8 kernels (gfx1151). Observes only; judged by criteria/h3rdna_*.py.

States: base = main, head = main + amd_ci/patches/h3rdna.diff. Both states: pytest of the new test files (+ the related
H3-Image suites). Head state only, after the files are fetched by throwaway loads, one fresh process per arm
(h3rdna/arm.py), 1024^2, 4 steps, Studio defaults otherwise (hosted int8 text encoder):

  a = main Auto (bf16 by fit)     b = main explicit int8 (torchao)      c = head explicit int8 (RDNA W8A8)
  e = head explicit int8 with UNSLOTH_H3_IMAGE_RDNA_SHARED_QKV=0 (strided / shared-QKV off: exactness + its gain)
  d = head Auto
  order: a1 b1 c1 e1 d1 d2 e2 c2 b2 a2 (base arms outside, head arms inside)

Then h3rdna/score.py (LPIPS / PSNR / max-abs; every arm against a1, plus the A/A and exactness pairs).

  python h3rdna_probe.py --state head --checkout states/head --out obs_head.json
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

TOOLS = HERE / "h3rdna"
TESTS = (
    "tests/test_h3_image_rdna_w8a8.py",
    "tests/test_h3_image_rocm_rdna_strided.py",
    "tests/test_diffusion_minimax_h3_image.py",
    "tests/test_h3_image_fp16_strided.py",
    "tests/test_h3_image_blackwell_strided.py",
    "tests/test_diffusion_rdna_eager_w8a8.py",
    "tests/test_diffusion_native_w8a8_rdna.py",
)
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
REPO = "MiniMaxAI/MiniMax-H3-Image"
FAM = "h3i"
AUTO: dict = {"model_kind": "pipeline"}
INT8 = {"model_kind": "pipeline", "transformer_quant": "int8"}
NOSHARED = {"UNSLOTH_H3_IMAGE_RDNA_SHARED_QKV": "0"}
ENGAGE_KEYS = ("minimax_h3_image", "diffusion.loaded", "RDNA", "rdna", "h3_attn", "speed levers", "transformer_quant",
               "hosted", "prequant", "Traceback", "Error")


def run_arm(tree: Path, tag: str, load: dict, gen: dict, env_extra: dict, outdir: Path, hf_home: Path,
            prompts: int, warmup: int, timeout: int = 7200, tf: str = "none", tf_ref: str = "",
            tf_prompts: int = 2) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(TOOLS / "arm.py"), "--root", str(backend), "--kind", "image",
           "--model", REPO, "--tag", f"{FAM}_{tag}", "--out", str(outdir), "--load", json.dumps(load),
           "--gen", json.dumps(gen), "--prompts", str(prompts), "--warmup", str(warmup), "--tf", tf,
           "--tf-ref", tf_ref or str(outdir / "tf_ref"), "--tf-prompts", str(tf_prompts),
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
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["log_tail"] = text[-4000:]
    rec["engage_lines"] = [x[:700] for x in text.splitlines() if any(k in x for k in ENGAGE_KEYS)][:300]
    for k in ("proc_load", "proc_end", "proc_dropped", "shapes"):
        rec.pop(k, None)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--prompts", type = int, default = 2)
    ap.add_argument("--warmup", type = int, default = 1)
    ap.add_argument("--steps", type = int, default = 4)
    ap.add_argument("--arms", default = "a1,b1,c1,e1,d1,d2,e2,c2,b2,a2")
    # accuracy mode: teacher-forced DiT outputs of every arm against the first a arm, and the per-layer check
    ap.add_argument("--tf", type = int, default = 0)
    ap.add_argument("--tf-prompts", type = int, default = 2)
    ap.add_argument("--layercmp", type = int, default = 0)
    # untimed loads that fetch the files: tag:tree:auto|int8 (Windows main refuses int8, so its fetch runs the head)
    ap.add_argument("--warm", default = "W1:base:auto,W2:base:int8")
    a = ap.parse_args()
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
    if a.state != "head":
        return 0
    trees = {"base": checkout.parent / "base", "head": checkout}
    if not (trees["base"] / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {trees['base']}"
        save()
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "h3rdna_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    arms_dir = out.parent / "h3rdna_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["disk_free_gb"] = round(shutil.disk_usage(work).free / 1e9, 1)
    obs["lpips_install"] = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--no-deps", "lpips"],
        capture_output = True, text = True).returncode
    obs["arms"], obs["scores"] = {}, {}
    gen = {"width": 1024, "height": 1024, "steps": a.steps}

    tf_ref = str(work / "tf_ref")

    def arm(tag, tree, load, env, prompts, warmup):
        tf = "none"
        if a.tf and prompts:
            tf = "save" if tag == "a1" else "compare"
        if a.layercmp and prompts:
            env = {**env, "H3_LAYERCMP": "1"}
        rec = run_arm(trees[tree], tag, load, gen, env, arms_dir, hf_home, prompts, warmup, tf = tf,
                      tf_ref = tf_ref, tf_prompts = a.tf_prompts)
        rec.update(side = tag.rstrip("0123456789"), family = FAM)
        obs["arms"][f"{FAM}_{tag}"] = rec
        obs["disk_free_gb_after_" + tag] = round(shutil.disk_usage(work).free / 1e9, 1)
        save()
        return rec

    # fetch through Studio itself (the files each load reads), untimed: bf16 shards + int8 encoder, then the hosted DiT
    for item in [x for x in a.warm.split(",") if x]:
        tag, tree, quant = item.split(":")
        arm(tag, tree, INT8 if quant == "int8" else AUTO, {}, 0, 0)
    spec = {"a": ("base", AUTO, {}), "b": ("base", INT8, {}), "c": ("head", INT8, {}), "e": ("head", INT8, NOSHARED),
            "d": ("head", AUTO, {})}
    for tag in [t for t in a.arms.split(",") if t]:
        tree, load, env = spec[tag[0]]
        arm(tag, tree, load, env, a.prompts, a.warmup)
    t0 = time.time()
    pairs = "b1:a1,c1:a1,d1:a1,e1:a1,a2:a1,b2:b1,c2:c1,d2:d1,e2:e1,e1:c1,e2:c2,c1:b1,f1:a1,g1:a1"
    try:
        sc = subprocess.run([sys.executable, "-u", str(TOOLS / "score.py"), "--out", str(arms_dir), "--family", FAM,
                             "--ref", "a1", "--pairs", pairs, "--kind", "image"],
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
