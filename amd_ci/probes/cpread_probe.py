#!/usr/bin/env python3
"""Probe: FLUX.3 Klein and Krea-2 cold load through Studio's per-component assembler on gfx1151 (observes only;
judged by criteria/cpread_ab.py).

Both states: tests/test_safetensors_pread_rocm_igpu.py of the checkout (pytest, junit ids).
Head state only (its sibling ``base`` checkout ran first): cpread/cpread_driver.py fetches the public snapshots
(unsloth/flux-3-image-klein, unsloth/Krea-2-Turbo; no token) and runs fresh-process arms
   M  base tree, H head tree, O head tree + UNSLOTH_CUSTOM_PIPELINE_PREAD=0   (2 rotating rounds)
   MP / HP  base / head with UNSLOTH_SAFETENSORS_PREAD=pread                  (round 1)
Each arm: cold read (Linux: POSIX_FADV_DONTNEED on every snapshot file; Windows: a fresh robocopy /J copy), whole load
seconds, per-component from_pretrained seconds, reader per shard, ROCm gate decision, peak RSS, image sha256.

  python cpread_probe.py --state head --checkout states/head --out obs_head.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "cpread"
TESTS = ("tests/test_safetensors_pread_rocm_igpu.py",)
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")


def run_pytest(checkout: Path, out: Path) -> dict:
    wd = checkout / "studio" / "backend"
    junit = out.with_name(out.stem + ".junit.xml")
    junit.unlink(missing_ok = True)
    tests = [t for t in TESTS if (wd / t).is_file()]
    cmd = [sys.executable, "-m", "pytest", "-q", "-rfEs", "--color=no", "-o", "addopts=", "-p", "no:cacheprovider",
           f"--junitxml={junit}", "-o", "junit_family=xunit1", *tests]
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS}
    env.update(HIP_VISIBLE_DEVICES = "", CUDA_VISIBLE_DEVICES = "")
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd = wd, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           timeout = 1800, env = env)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    res = {"rc": rc, "seconds": round(time.time() - t0, 1), "files": tests, "tail": tail, "cases": {}}
    if junit.is_file():
        for tc in ET.parse(junit).getroot().iter("testcase"):
            kind = "passed"
            for child in tc:
                if child.tag in ("failure", "error"):
                    kind = "failed"
                elif child.tag == "skipped":
                    kind = "skipped"
            res["cases"][f"{tc.get('classname')}::{tc.get('name')}"] = kind
    for kind in ("passed", "failed", "skipped"):
        res[kind] = sum(v == kind for v in res["cases"].values())
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--rounds", type = int, default = 2)
    ap.add_argument("--models", default = "flux3,krea2")
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "platform": sys.platform}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        obs["rev"] = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output = True,
                                    text = True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    obs["pytest"] = run_pytest(checkout, out)
    save()
    if a.state != "head":
        return 0
    base = checkout.parent / "base"
    if not (base / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {base}"
        save()
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "cpread_work"
    work.mkdir(parents = True, exist_ok = True)
    res_path = out.parent / "cpread_results.json"
    cmd = [sys.executable, "-u", str(TOOLS / "cpread_driver.py"), "--py", sys.executable, "--main", str(base),
           "--head", str(checkout), "--work", str(work), "--out", str(res_path), "--models", a.models,
           "--rounds", str(a.rounds), "--forced", "--fetch"]
    if sys.platform == "win32":
        cmd.append("--copy")
    t0 = time.time()
    log = out.parent / "cpread_driver.log"
    with open(log, "w", encoding = "utf-8") as fh:
        try:
            obs["driver_rc"] = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = 4 * 3600).returncode
        except subprocess.TimeoutExpired:
            obs["driver_rc"] = "timeout"
    obs["driver_seconds"] = round(time.time() - t0, 1)
    obs["driver_log_tail"] = log.read_text(encoding = "utf-8", errors = "replace")[-6000:]
    try:
        obs["results"] = json.loads(res_path.read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["results"] = {"error": repr(exc)[:300]}
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
