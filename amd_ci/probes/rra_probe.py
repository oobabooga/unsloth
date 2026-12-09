#!/usr/bin/env python3
"""Probe: Studio resident-group readahead (diffusion_resident_readahead), base vs head load + render on gfx1151.
Observes only; judged by criteria/rra_regression.py.

Base state: environment only. Head state (the base tree is the sibling ``base`` checkout): fetch the public weights
token-free once into the job's HF cache, then fresh-process arms (rra/arm.py): W (base tree, warm-up, not judged),
then B1 base, H1 head, H2 head, B2 base. Before every arm the weight files are dropped from the page cache
(posix_fadvise DONTNEED) so each load starts cold alike. Per arm: load seconds, every _keep_groups_resident call
(MiB kept, seconds), readahead engagements, "diffusion.resident_readahead" log lines, render seconds and the sha256 of
the RGB pixels (1024x1024, seed 1234, family default steps). Pixel max abs diffs between arms are computed here.

  python rra_probe.py --state head --checkout states/head --out obs_head.json [--model unsloth/flux-3-image-klein]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM = HERE / "rra" / "arm.py"
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN")
IGNORE = ["*.png", "*.jpg", "*.jpeg", "*.webp", "variants/*", "assets/*"]
ORDER = (("W", "base"), ("B1", "base"), ("H1", "head"), ("H2", "head"), ("B2", "base"))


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
    size = sum(os.path.getsize(p) for p in glob.glob(f"{hf_home}/hub/**/*", recursive = True)
               if os.path.isfile(p) and not os.path.islink(p))
    return {"repo": repo, "rc": r.returncode, "seconds": round(time.time() - t0, 1), "gib": round(size / 2**30, 2),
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


def run_arm(tag: str, tree: Path, model: str, arms_dir: Path, hf_home: Path, work: Path, no_render: bool) -> dict:
    backend = tree / "studio" / "backend"
    cmd = [sys.executable, "-u", str(ARM), "--root", str(backend), "--model", model, "--tag", tag,
           "--out", str(arms_dir)]
    if no_render:
        cmd.append("--no-render")
    log = arms_dir / f"{tag}.log"
    t0 = time.time()
    try:
        with open(log, "w", encoding = "utf-8") as fh:
            rc = subprocess.run(cmd, cwd = backend, stdout = fh, stderr = subprocess.STDOUT,
                                env = arm_env(hf_home, work / f"home_{tag}"), timeout = 5400).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        rec = json.loads((arms_dir / tag / "record.json").read_text(encoding = "utf-8"))
    except Exception as exc:  # noqa: BLE001
        rec = {"verdict": "error", "error": f"no record: {exc}"[:300]}
    rec["rc"] = rc
    rec["arm_seconds"] = round(time.time() - t0, 1)
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["readahead_log_lines"] = [x[:400] for x in text.splitlines() if "diffusion.resident_readahead" in x][:20]
    rec["memory_log_lines"] = [x[:400] for x in text.splitlines() if "diffusion.memory" in x][:20]
    rec["log_tail"] = text[-3000:]
    return rec


def max_abs(a: Path, b: Path):
    try:
        import numpy as np

        x, y = np.load(a).astype("int16"), np.load(b).astype("int16")
        if x.shape != y.shape:
            return f"shape {x.shape} vs {y.shape}"
        return int(np.abs(x - y).max())
    except Exception as exc:  # noqa: BLE001
        return f"error {exc!r}"[:200]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--model", default = "unsloth/flux-3-image-klein")
    a = ap.parse_args()
    for k in TOKEN_VARS:
        os.environ.pop(k, None)
    out = Path(a.out).resolve()
    checkout = Path(a.checkout).resolve()
    obs: dict = {"state": a.state, "python": sys.executable, "checkout": str(checkout), "model": a.model}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        r = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output = True, text = True)
        obs["rev"] = r.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    obs["readahead_module"] = (checkout / "studio/backend/core/inference/diffusion_resident_readahead.py").is_file()
    save()
    if a.state != "head":
        return 0
    base = checkout.parent / "base"
    if not (base / "studio").is_dir():
        obs["driver_error"] = f"no base checkout at {base}"
        save()
        return 0
    obs["base_readahead_module"] = (base / "studio/backend/core/inference/diffusion_resident_readahead.py").is_file()
    trees = {"base": base, "head": checkout}
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "rra_work"
    work.mkdir(parents = True, exist_ok = True)
    hf_home = work / "hf"
    arms_dir = out.parent / "rra_arms"
    arms_dir.mkdir(parents = True, exist_ok = True)
    obs["mem_total_mib"] = meminfo().get("MemTotal")
    obs["fetch"] = fetch(a.model, hf_home, work)
    save()
    if obs["fetch"]["rc"] != 0:
        obs["driver_error"] = "fetch failed"
        save()
        return 0
    obs["arms"] = {}
    for tag, side in ORDER:
        drop = drop_cache(hf_home)
        rec = run_arm(tag, trees[side], a.model, arms_dir, hf_home, work, no_render = False)
        rec.update(side = side, drop = drop)
        obs["arms"][tag] = rec
        save()
    px = {t: arms_dir / t / "pixels.npy" for t in obs["arms"]}
    obs["max_abs"] = {f"{x}-{y}": max_abs(px[x], px[y]) for x, y in
                      (("B1", "B2"), ("H1", "B1"), ("H2", "B1"), ("H1", "B2"), ("H2", "B2"), ("H1", "H2"), ("W", "B1"))}
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
