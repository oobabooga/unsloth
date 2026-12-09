#!/usr/bin/env python3
"""Probe: do the ROCm load probes (regional compile, SDPA children, RDNA W8A8 parity) persist across processes?
Observes only; judged by criteria/rpc_cache.py (diagnostic).

Both states: pytest of the head's tests/test_diffusion_rocm_probe_cache.py against the state's tree (the base tree
gets the head's file copied in, since it lacks it).
Head state only (its sibling ``base`` checkout ran first): fetch the model once (token-free) into a shared HF_HOME,
then per tree (base, head): a fresh UNSLOTH_STUDIO_HOME + TORCHINDUCTOR_CACHE_DIR + TRITON_CACHE_DIR, process p1,
then process p2 on the same dirs (rpc/arm.py: Studio DiffusionBackend load at defaults, one 512^2 render, fixed seed).
Then (head tree) diffusion_rocm_compile._probe twice in fresh processes with fresh Inductor dirs: natural, and with
_cpu_limit patched to 4 (compile_threads=1).

  python rpc_probe.py --state head --checkout states/head --out obs_head.json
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
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "rpc"
TEST = "tests/test_diffusion_rocm_probe_cache.py"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
MODELS = [("unsloth/flux-3-image-klein", ["*.png", "*.jpg", "variants/*"]),
          ("Tongyi-MAI/Z-Image-Turbo", ["*.png", "*.jpg", "*.md"])]
LOAD = {"speed_mode": "default"}
ARM_ENV = {"UNSLOTH_DIFFUSION_ROCM_FLASH": "0"}
LOG_RE = re.compile(r"regional compile probe|stored verdict|from the probe cache|ROCm SDPA|int8 W8A8 on|probe cache")


def base_env() -> dict:
    return {k: v for k, v in os.environ.items() if k not in TOKEN_VARS and k not in ("CI", "PYTHONPATH")}


def arm_env(hf_home: Path, extra: dict) -> dict:
    env = base_env()
    env.update({"HF_HOME": str(hf_home), "PYTHONUNBUFFERED": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_ETAG_TIMEOUT": "60", "HF_HUB_DOWNLOAD_TIMEOUT": "120",
                "UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
    env.update(extra)
    return env


def pytest(checkout: Path, test_src: Path, out: Path) -> dict:
    wd = checkout / "studio" / "backend"
    dst = wd / TEST
    copied = False
    if not dst.is_file() and test_src.is_file():
        shutil.copyfile(test_src, dst)
        copied = True
    junit = out.with_name(out.stem + ".junit.xml")
    junit.unlink(missing_ok = True)
    if not dst.is_file():
        return {"rc": "no test file", "cases": {}, "copied_from_head": False}
    cmd = [sys.executable, "-m", "pytest", "-q", "-rfEs", "--color=no", "-o", "addopts=", "-p", "no:cacheprovider",
           f"--junitxml={junit}", "-o", "junit_family=xunit1", TEST]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd = wd, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           timeout = 1800)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-5000:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    res = {"rc": rc, "seconds": round(time.time() - t0, 1), "tail": tail, "cases": {}, "copied_from_head": copied}
    if junit.is_file():
        for tc in ET.parse(junit).getroot().iter("testcase"):
            name = f"{tc.get('classname')}::{tc.get('name')}"
            kind = "passed"
            for child in tc:
                if child.tag in ("failure", "error"):
                    kind = "failed"
                elif child.tag == "skipped":
                    kind = "skipped"
            res["cases"][name] = kind
    for kind in ("passed", "failed", "skipped"):
        res[kind] = sum(v == kind for v in res["cases"].values())
    if copied:
        dst.unlink(missing_ok = True)
    return res


def fetch(repo: str, ignore: list, hf_home: Path) -> dict:
    code = ("import sys, json, time; from huggingface_hub import snapshot_download\n"
            "t=time.time()\n"
            "for i in range(6):\n"
            "    try:\n"
            "        p=snapshot_download(sys.argv[1], ignore_patterns=json.loads(sys.argv[2]), token=False,"
            " max_workers=8); break\n"
            "    except Exception as e:\n"
            "        print('retry', i, repr(e)[:300], flush=True); time.sleep(20)\n"
            "else:\n"
            "    raise SystemExit(3)\n"
            "print('FETCHED', p, round(time.time()-t,1), flush=True)\n")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-c", code, repo, json.dumps(ignore)], capture_output = True, text = True,
                       encoding = "utf-8", errors = "replace", env = arm_env(hf_home, {}), timeout = 7200)
    return {"repo": repo, "rc": r.returncode, "seconds": round(time.time() - t0, 1),
            "tail": (r.stdout + r.stderr)[-1500:]}


def run_arm(tree: Path, repo: str, tag: str, dirs: dict, outdir: Path, hf_home: Path, timeout: int = 5400) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(TOOLS / "arm.py"), "--root", str(backend), "--model", repo, "--tag", tag,
           "--out", str(outdir), "--load", json.dumps(LOAD)]
    log = outdir / f"{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = arm_env(hf_home, {**ARM_ENV, **{k: str(v) for k, v in dirs.items()}}),
                                timeout = timeout).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((outdir / f"{tag}.record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec["rc"] = rc
    rec["wall_s"] = round(time.time() - t0, 1)
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["stdout_probe_lines"] = [ln.strip()[:800] for ln in text.splitlines() if LOG_RE.search(ln)][:80]
    rec["log_tail"] = text[-2500:]
    return rec


def run_cap(tree: Path, tag: str, cpus: int, work: Path, outdir: Path, hf_home: Path) -> dict:
    backend = tree / "studio" / "backend"
    ind = work / f"cap_{tag}_inductor"
    tri = work / f"cap_{tag}_triton"
    dst = outdir / f"cap_{tag}.json"
    cmd = [sys.executable, "-u", str(TOOLS / "cap.py"), "--root", str(backend), "--out", str(dst)]
    if cpus:
        cmd += ["--cpus", str(cpus)]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd = backend, capture_output = True, text = True, encoding = "utf-8",
                           errors = "replace", timeout = 1800,
                           env = arm_env(hf_home, {"TORCHINDUCTOR_CACHE_DIR": str(ind), "TRITON_CACHE_DIR": str(tri),
                                                   "UNSLOTH_STUDIO_HOME": str(work / f"cap_{tag}_home")}))
        res = json.loads(dst.read_text(encoding = "utf-8"))
        res["rc"] = r.returncode
        res["tail"] = (r.stdout + r.stderr)[-1500:]
    except Exception as exc:  # noqa: BLE001
        res = {"error": repr(exc)[:500]}
    res["wall_s"] = round(time.time() - t0, 1)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--no-cap", action = "store_true")
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "platform": sys.platform}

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
    head_tree = checkout if a.state == "head" else checkout.parent / "head"
    obs["pytest"] = pytest(checkout, head_tree / "studio" / "backend" / TEST, out)
    save()
    if a.state != "head":
        return 0
    trees = {"base": checkout.parent / "base", "head": checkout}
    if not (trees["base"] / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {trees['base']}"
        save()
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "rpc_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    arms_dir = out.parent / "rpc_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["fetch"] = []
    obs["arms"] = {}
    for repo, ignore in MODELS:
        got = fetch(repo, ignore, hf_home)
        obs["fetch"].append(got)
        save()
        if got["rc"] != 0:
            continue
        obs["model"] = repo
        obs["arms"] = {}
        for side in ("base", "head"):
            sdir = work / f"{repo.split('/')[-1]}_{side}"
            dirs = {"UNSLOTH_STUDIO_HOME": sdir / "studio_home", "TORCHINDUCTOR_CACHE_DIR": sdir / "inductor",
                    "TRITON_CACHE_DIR": sdir / "triton"}
            for p in ("p1", "p2"):
                tag = f"{side}_{p}"
                rec = run_arm(trees[side], repo, tag, dirs, arms_dir, hf_home)
                rec.update(side = side, proc = p)
                obs["arms"][tag] = rec
                save()
                if tag == "base_p1" and "load failed" in str(rec.get("error")):
                    break
            if "load failed" in str(obs["arms"]["base_p1"].get("error")):
                break
        if "load failed" not in str(obs["arms"]["base_p1"].get("error")):
            break
        obs.setdefault("failed_models", {})[repo] = obs["arms"]
    save()
    if not a.no_cap:
        obs["cap"] = {"natural": run_cap(trees["head"], "natural", 0, work, arms_dir, hf_home),
                      "cpus4": run_cap(trees["head"], "cpus4", 4, work, arms_dir, hf_home)}
        save()
    shutil.rmtree(hf_home / "hub", ignore_errors = True)
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
