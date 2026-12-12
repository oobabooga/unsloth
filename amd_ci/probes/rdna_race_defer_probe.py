#!/usr/bin/env python3
"""Probe: the RDNA int8 tile race moved off the request path (diffusion_rdna_int8_tile_race defer), Studio
Qwen-Image-2.1 on gfx1151 Linux, 8 steps. Observes only (criteria/rdna_race_defer.py).

The base state records its checkout and skips; the head state runs every arm, each in a fresh process (rrd/child.py),
interleaved with rotating order, --reps repeats:
  base     base tree (main), default env: the inline race
  off      head, UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE=0
  defer    head, default env (race deferred to idle time)
  inline   head, UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE_DEFER=0
case a: empty tile store + empty Triton cache per process: 1024, idle, 1024, 1344.
case b: the store a case-a defer process left + a warm Triton cache: 1024, idle, 1024 (off / defer / inline).
No HF token reaches the children.

  python rdna_race_defer_probe.py --state head --checkout <tree> --out obs.json [--reps 3] [--steps 8]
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

RACE = "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"
DEFER = "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE_DEFER"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--steps", type = int, default = 8)
    ap.add_argument("--only-rest", action = "store_true",
                    help = "case a2 only: off / defer / inline, 1024, idle (+5 s rest in every arm), 1024")
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "runs": {}}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    for k in [k for k in os.environ if k.startswith("HF_TOKEN") or k == "HUGGING_FACE_HUB_TOKEN"]:
        os.environ.pop(k, None)
    checkouts = json.loads(os.environ.get("AMD_CI_STATE_CHECKOUTS") or "{}")
    if a.state != "head":
        obs["skipped"] = "every arm runs in the head state's probe (interleaved base / head processes)"
        save()
        return 0
    base_tree = checkouts.get("base")
    obs["base_checkout"], obs["head_checkout"] = base_tree, a.checkout
    if not base_tree or not Path(base_tree).is_dir():
        obs["verdict"] = f"no base checkout in AMD_CI_STATE_CHECKOUTS: {checkouts}"
        save()
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or "/tmp") / "rrd"
    work.mkdir(parents = True, exist_ok = True)
    logs = out.parent / "rrd_logs"
    logs.mkdir(parents = True, exist_ok = True)
    child = Path(__file__).resolve().parent / "rrd" / "child.py"
    saved_store = work / "store_after_case_a_defer.json"
    obs["store_path"] = None
    arms = {"base": (base_tree, {}), "off": (a.checkout, {RACE: "0"}), "defer": (a.checkout, {}),
            "inline": (a.checkout, {DEFER: "0"})}

    def run(label, arm, store, triton, plan, rest = False):
        tree, extra = arms[arm]
        env = dict(os.environ)
        env.pop(RACE, None)
        env.pop(DEFER, None)
        env.update(extra)
        env["TRITON_CACHE_DIR"] = str(triton)
        if arm == "base":
            # the base tree first; its own import audit dir, so the head state's audit stays the head's
            pp = [p for p in (env.get("PYTHONPATH") or "").split(os.pathsep) if p and Path(p).resolve()
                  != Path(a.checkout).resolve()]
            env["PYTHONPATH"] = os.pathsep.join([base_tree] + pp)
            env["AMD_CI_CHECKOUT"] = base_tree
            if env.get("AMD_CI_AUDIT_DIR"):
                aud = work / "audit_base"
                aud.mkdir(parents = True, exist_ok = True)
                env["AMD_CI_AUDIT_DIR"] = str(aud)
        rec_path = work / f"{label}.json"
        rec_path.unlink(missing_ok = True)
        cmd = [sys.executable, "-u", str(child), "--checkout", tree, "--out", str(rec_path), "--label", label,
               "--store", store, "--plan", plan, "--steps", str(a.steps)] + (["--rest-after"] if rest else [])
        t0 = time.perf_counter()
        with open(logs / f"{label}.log", "wb") as fh:
            try:
                rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = 2700).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = json.loads(rec_path.read_text(encoding = "utf-8")) if rec_path.is_file() else {"ok": False}
        rec["rc"], rec["wall_proc_s"], rec["arm"] = rc, round(time.perf_counter() - t0, 1), arm
        obs["runs"][label] = rec
        if arm == "defer":  # the head tree's store (a store file is per source: the base tree has its own)
            obs["store_path"] = rec.get("store_path") or obs["store_path"]
        save()
        print(label, rc, rec.get("ok"), rec.get("load_s"), [(r.get("wall_s"), r.get("decides_request"))
              for r in rec.get("renders", [])], [i.get("done_s") for i in rec.get("idles", [])], rec.get("error"),
              flush = True)
        return rec

    tc_b = work / "triton_b"
    shutil.rmtree(tc_b, ignore_errors = True)
    warm = run("warm", "defer", "delete", tc_b, "1024,idle")
    if not warm.get("ok"):
        obs["verdict"] = "warm run failed"
        save()
        return 0
    if a.only_rest:
        order = ["off", "defer", "inline"]
        for i in range(a.reps):
            for arm in order[i:] + order[:i]:
                tc = work / f"triton_a2_{arm}{i + 1}"
                shutil.rmtree(tc, ignore_errors = True)
                run(f"a2_{arm}{i + 1}", arm, "delete", tc, "1024,idle,1024", rest = True)
                shutil.rmtree(tc, ignore_errors = True)
        obs["verdict"] = "ok"
        save()
        return 0
    run("warm_base", "base", "delete", work / "triton_wb", "1024")
    order = ["base", "off", "defer", "inline"]
    for i in range(a.reps):
        for arm in order[i:] + order[:i]:
            tc = work / f"triton_a_{arm}{i + 1}"
            shutil.rmtree(tc, ignore_errors = True)
            run(f"a_{arm}{i + 1}", arm, "delete", tc, "1024,idle,1024,1344")
            if arm == "defer":
                sp = obs.get("store_path")
                if sp and Path(sp).is_file():
                    shutil.copyfile(sp, saved_store)
            shutil.rmtree(tc, ignore_errors = True)
    obs["store_saved"] = json.loads(saved_store.read_text(encoding = "utf-8")) if saved_store.is_file() else None
    order = ["off", "defer", "inline"]
    for i in range(a.reps):
        for arm in order[i:] + order[:i]:
            sp = obs.get("store_path")
            if sp and saved_store.is_file():
                shutil.copyfile(saved_store, sp)
            run(f"b_{arm}{i + 1}", arm, "keep", tc_b, "1024,idle,1024")
    obs["verdict"] = "ok"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
