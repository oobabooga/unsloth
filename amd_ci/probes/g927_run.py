#!/usr/bin/env python3
"""G927 driver: runs g927_cell.py cells one process each, sequentially; one JSON (--out) with every cell.
Per cell: rc, the cell's own JSON, 'Unsloth:' lines and the log tail; disk cell: spill dir listing after exit."""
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
ap = argparse.ArgumentParser()
ap.add_argument("--cells", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--workdir", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--cell-timeout", type = int, default = 1800)
ap.add_argument("--steps", type = int, default = 30)
ap.add_argument("--free-gb", type = float, default = 4.0)
ap.add_argument("--host-limit", default = "350MB")
args = ap.parse_args()
args.workdir.mkdir(parents = True, exist_ok = True)
obs: dict = {"platform": sys.platform, "cells": {}, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def dump():
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def listing(d: Path):
    if not d.exists():
        return {"exists": False}
    files = [p for p in d.rglob("*") if p.is_file()]
    return {"exists": True, "files": [str(p.relative_to(d)) for p in files][:20], "bytes": sum(p.stat().st_size for p in files)}


for cell in [c for c in args.cells.split(",") if c]:
    cdir = args.workdir / f"c_{cell}"
    if cdir.exists():
        shutil.rmtree(cdir, ignore_errors = True)
    cdir.mkdir(parents = True)
    out, log = cdir / "cell.json", cdir / "cell.log"
    env = dict(os.environ)
    env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "UNSLOTH_COMPILE_LOCATION": str(cdir / "unsloth_compiled_cache"),
                "G927_MODELS": str(args.workdir / "models")})
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "UNSLOTH_FORCE_UMA", "UNSLOTH_LORA_BASE_INT8", "UNSLOTH_OFFLOAD_DISK_DIR", "UNSLOTH_OFFLOAD_HOST_LIMIT"):
        env.pop(k, None)
    spill = None
    base = cell
    if cell.endswith("_nouma"):
        # exercise the offload machinery on an integrated GPU (Unsloth refuses it there by default)
        env["UNSLOTH_FORCE_UMA"] = "0"
        base = cell[: -len("_nouma")]
    if base == "int8_env":
        env["UNSLOTH_LORA_BASE_INT8"] = "1"
    if base == "disk":
        spill = cdir / "spill"
        spill.mkdir()
        env["UNSLOTH_OFFLOAD_DISK_DIR"] = str(spill)
        env["UNSLOTH_OFFLOAD_HOST_LIMIT"] = args.host_limit
    cmd = [args.python, "-u", str(HERE / "g927_cell.py"), "--cell", base, "--out", str(out), "--workdir", str(cdir),
           "--steps", str(args.steps), "--free-gb", str(args.free_gb), "--host-limit", args.host_limit]
    t = time.time()
    with open(log, "w", encoding = "utf-8", errors = "replace") as fh:
        try:
            rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, cwd = str(cdir),
                                timeout = args.cell_timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    rec: dict = {"rc": rc, "wall_s": round(time.time() - t, 1)}
    if out.is_file():
        try:
            rec.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["json_error"] = repr(e)
    text = log.read_text(encoding = "utf-8", errors = "replace") if log.is_file() else ""
    rec["unsloth_lines"] = [ln.strip()[:400] for ln in text.splitlines() if "Unsloth" in ln and "Unsloth Zoo will now patch" not in ln][:40]
    rec["n_tracebacks"] = text.count("Traceback (most recent call last)")
    rec["log_tail"] = text[-2500:]
    rec["segfault"] = bool(re.search(r"Segmentation fault|core dumped|SIGSEGV|Memory access fault", text))
    if spill is not None:
        rec["spill_after_exit"] = listing(spill)
    for d in ("adapter", "trainer_out", "unsloth_compiled_cache"):
        shutil.rmtree(cdir / d, ignore_errors = True) if d != "adapter" else None
    obs["cells"][cell] = rec
    dump()
obs["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
dump()
