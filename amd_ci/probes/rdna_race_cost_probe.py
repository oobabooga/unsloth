#!/usr/bin/env python3
"""Probe: what the RDNA W8A8 int8 GEMM tile race (diffusion_rdna_int8_tile_race) adds to Studio's first Qwen-Image-2.1
render on gfx1151 Linux. Observes only (criteria/rdna_race_cost.py). Head tree only (head = main + a no-op file).

Fresh process per arm (probes/rrc/child.py), arms interleaved off / on:
  warm      one untimed process (downloads, Inductor cache, and a race that warms the case-b Triton cache)
  case a    empty tile store + empty Triton cache per process: 1024^2, 1024^2 again, 1328^2
  case b    the store case a left behind + a warm Triton cache: one 1024^2 render (the once-per-process re-check)
  off = UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE=0, on = unset (default auto).

  python rdna_race_cost_probe.py --state head --checkout <tree> --out obs.json [--reps 3] [--steps 8]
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

ENV = "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--steps", type = int, default = 8)
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "runs": {}}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    if a.state != "head":
        obs["skipped"] = "measured on the head tree only"
        save()
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or "/tmp") / "rrc"
    work.mkdir(parents = True, exist_ok = True)
    logs = out.parent / "rrc_logs"
    logs.mkdir(parents = True, exist_ok = True)
    child = Path(__file__).resolve().parent / "rrc" / "child.py"
    for k in [k for k in os.environ if k.startswith("HF_TOKEN") or k == "HUGGING_FACE_HUB_TOKEN"]:
        os.environ.pop(k, None)
    saved_store = work / "store_after_case_a.json"
    obs["store_path"] = None

    def run(label, race_on, store, triton, sizes):
        env = dict(os.environ)
        env.pop(ENV, None)
        if not race_on:
            env[ENV] = "0"
        env["TRITON_CACHE_DIR"] = str(triton)
        rec_path = work / f"{label}.json"
        rec_path.unlink(missing_ok = True)
        cmd = [sys.executable, "-u", str(child), "--checkout", a.checkout, "--out", str(rec_path), "--label", label,
               "--store", store, "--sizes", sizes, "--steps", str(a.steps)]
        t0 = time.perf_counter()
        with open(logs / f"{label}.log", "wb") as fh:
            try:
                rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = 2400).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = json.loads(rec_path.read_text(encoding = "utf-8")) if rec_path.is_file() else {"ok": False}
        rec["rc"], rec["wall_proc_s"], rec["race_on"] = rc, round(time.perf_counter() - t0, 1), race_on
        obs["runs"][label] = rec
        obs["store_path"] = rec.get("store_path") or obs["store_path"]
        save()
        print(label, rc, rec.get("ok"), rec.get("load_s"), [r.get("wall_s") for r in rec.get("renders", [])],
              [r.get("race_s") for r in rec.get("renders", [])], rec.get("error"), flush = True)
        return rec

    tc_b = work / "triton_b"
    shutil.rmtree(tc_b, ignore_errors = True)
    warm = run("warm", True, "delete", tc_b, "1024")
    if not warm.get("ok"):
        obs["verdict"] = "warm run failed"
        save()
        return 0
    for i in range(1, a.reps + 1):
        for arm in ("off", "on") if i % 2 else ("on", "off"):
            tc = work / f"triton_a_{arm}{i}"
            shutil.rmtree(tc, ignore_errors = True)
            run(f"a_{arm}{i}", arm == "on", "delete", tc, "1024,1024,1328")
            if arm == "on":
                sp = obs.get("store_path")
                if sp and Path(sp).is_file():
                    shutil.copyfile(sp, saved_store)
            shutil.rmtree(tc, ignore_errors = True)
    obs["store_saved"] = json.loads(saved_store.read_text(encoding = "utf-8")) if saved_store.is_file() else None
    for i in range(1, a.reps + 1):
        for arm in ("off", "on") if i % 2 else ("on", "off"):
            sp = obs.get("store_path")
            if sp and saved_store.is_file():
                shutil.copyfile(saved_store, sp)
            run(f"b_{arm}{i}", arm == "on", "keep", tc_b, "1024")
    obs["verdict"] = "ok"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
