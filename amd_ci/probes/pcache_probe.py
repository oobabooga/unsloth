#!/usr/bin/env python3
"""Probe: #22307 (persist the ROCm compile, SDPA and RDNA W8A8 load probes). Observes only; judged by
criteria/pcache_persist.py.

Per state: two fresh Studio processes in a row (pcache/arm.py) sharing ONE fresh Studio home, each an int8 load of
the model + one 1024x1024 render at seed 1234 (family default steps). Before each, the weight files are dropped from
the page cache. The base state first runs one unjudged warm-up process in a separate home (downloads are done
before it, token-free, into the job's shared HF cache). Records per process: load s, each probe's real runs and
seconds, cache-hit log lines, namespace fingerprints (head tree), render s, pixel sha256.

  python pcache_probe.py --state head --checkout states/head --out obs_head.json [--model unsloth/flux-3-image-klein]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM = HERE / "pcache" / "arm.py"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
IGNORE = ["*.png", "*.jpg", "*.jpeg", "*.webp", "variants/*", "assets/*"]
HIT_MARKERS = ("from the probe cache", "stored verdict")


def meminfo() -> dict:
    res = {}
    with open("/proc/meminfo", encoding = "utf-8") as fh:
        for line in fh:
            k, v = line.split(":", 1)
            res[k] = int(v.split()[0]) // 1024
    return res


def arm_env(hf_home: Path, studio_home: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in TOKEN_VARS and k not in ("CI", "PYTHONPATH")}
    env.update({"HF_HOME": str(hf_home), "PYTHONUNBUFFERED": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_ETAG_TIMEOUT": "60", "HF_HUB_DOWNLOAD_TIMEOUT": "120",
                "PYTHONIOENCODING": "utf-8", "UNSLOTH_STUDIO_HOME": str(studio_home)})
    return env


def fetch(repo: str, hf_home: Path, work: Path) -> dict:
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
    r = subprocess.run([sys.executable, "-c", code, repo, json.dumps(IGNORE)], capture_output = True, text = True,
                       encoding = "utf-8", errors = "replace", env = arm_env(hf_home, work / "home_fetch"),
                       timeout = 7200)
    return {"repo": repo, "rc": r.returncode, "seconds": round(time.time() - t0, 1),
            "tail": (r.stdout + r.stderr)[-1500:]}


def drop_cache(hf_home: Path) -> dict:
    before = meminfo().get("Cached")
    n = 0
    for path in glob.glob(f"{hf_home}/hub/**/*", recursive = True):
        if os.path.isfile(path) and not os.path.islink(path):
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
                n += 1
            except OSError:
                pass
    time.sleep(1)
    return {"files": n, "cached_before_mib": before, "cached_after_mib": meminfo().get("Cached")}


def run_arm(tag: str, tree: Path, model: str, arms_dir: Path, hf_home: Path, home: Path, load: str) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(ARM), "--root", str(backend), "--model", model, "--tag", tag,
           "--out", str(arms_dir), "--load", load]
    log = arms_dir / f"{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = arm_env(hf_home, home), timeout = 5400).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((arms_dir / tag / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec["rc"] = rc
    rec["arm_seconds"] = round(time.time() - t0, 1)
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    lines = text.splitlines()
    rec["hit_lines"] = [x[:400] for x in lines if ("ROCm SDPA kernels" in x and "from the probe cache" in x)
                        or ("regional compile probe" in x and "stored verdict" in x)][:20]
    rec["probe_lines"] = [x[:400] for x in lines if ("ROCm regional compile probe" in x or "ROCm SDPA kernels" in x
                                                    or "w8a8" in x.lower() or "PCACHE_PROBE_RAN" in x)][:30]
    rec["log_tail"] = text[-3000:]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--model", default = "unsloth/flux-3-image-klein")
    ap.add_argument("--load", default = '{"transformer_quant": "int8"}')
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    obs: dict = {"state": a.state, "checkout": str(checkout), "model": a.model, "load": a.load}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        obs["rev"] = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output = True,
                                    text = True).stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "pcache_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    arms_dir = out.parent / "pcache_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["fetch"] = fetch(a.model, hf_home, work)
    save()
    if obs["fetch"]["rc"] != 0:
        obs["driver_error"] = "fetch failed"
        save()
        return 0
    backend_tree = checkout
    obs["arms"] = {}
    tags = ([("W", work / f"home_{a.state}_warm")] if a.state == "base" else []) + [
        ("P1", work / f"home_{a.state}"), ("P2", work / f"home_{a.state}")]
    home = work / f"home_{a.state}"
    shutil.rmtree(home, ignore_errors = True)
    for tag, h in tags:
        drop = drop_cache(hf_home)
        rec = run_arm(f"{a.state}_{tag}", backend_tree, a.model, arms_dir, hf_home, h, a.load)
        rec["drop"] = drop
        obs["arms"][tag] = rec
        save()
    try:
        import numpy as np

        x = np.load(arms_dir / f"{a.state}_P1" / "pixels.npy").astype("int16")
        y = np.load(arms_dir / f"{a.state}_P2" / "pixels.npy").astype("int16")
        obs["p1_p2_max_abs"] = int(np.abs(x - y).max()) if x.shape == y.shape else f"shape {x.shape} {y.shape}"
    except Exception as exc:  # noqa: BLE001
        obs["p1_p2_max_abs"] = f"error {exc!r}"[:200]
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
