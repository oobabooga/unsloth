#!/usr/bin/env python3
"""Probe: RDNA W8A8 GEMM with discarded M / N lanes redirected to index 0 (UNSLOTH_NATIVE_INT8_RDNA_ZERO_TAIL=1)
vs main's modulo indexing. Observes only (criteria/rdna_lanes.py). The base state records its checkout and skips;
the head state runs:
  micro  rdl/micro.py on the head tree: main's kernel (ZERO_TAIL=False is main's source) vs the redirect, every tile,
         Qwen-Image-2.1 / FLUX.3 Klein shapes, an interleaved A/A arm, torch.equal outputs + ragged exact set.
  e2e    rdl/e2e.py: Studio Qwen-Image-2.1 (AUTO INT8 W8A8) 1024^2, 8 steps, two renders per fresh process;
         arms base (base tree) / head (head tree + ZERO_TAIL=1), tile race off in both (today's tile), a warm
         process per arm first (own Triton cache), then --reps interleaved rotating repeats.
No HF token reaches the children.

  python rdna_lanes_probe.py --state head --checkout <tree> --out obs.json [--reps 3] [--part micro,e2e]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ZT = "UNSLOTH_NATIVE_INT8_RDNA_ZERO_TAIL"
RACE = "UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--reps", type = int, default = 3)
    ap.add_argument("--steps", type = int, default = 8)
    ap.add_argument("--part", default = "micro,e2e")
    a = ap.parse_args()
    out = Path(a.out)
    obs: dict = {"state": a.state, "runs": {}, "parts": a.part, "platform": sys.platform}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    for k in [k for k in os.environ if k.startswith("HF_TOKEN") or k in ("HUGGING_FACE_HUB_TOKEN",
                                                                           "HUGGINGFACE_HUB_TOKEN")]:
        os.environ.pop(k, None)
    checkouts = json.loads(os.environ.get("AMD_CI_STATE_CHECKOUTS") or "{}")
    if a.state != "head":
        obs["skipped"] = "every arm runs in the head state's probe (interleaved base / head processes)"
        save()
        return 0
    base_tree = checkouts.get("base")
    obs["base_checkout"], obs["head_checkout"] = base_tree, a.checkout
    work = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or "/tmp") / "rdl"
    work.mkdir(parents = True, exist_ok = True)
    logs = out.parent / "rdl_logs"
    logs.mkdir(parents = True, exist_ok = True)
    here = Path(__file__).resolve().parent / "rdl"
    parts = a.part.split(",")

    def proc(label, cmd, env, timeout):
        t0 = time.perf_counter()
        with open(logs / f"{label}.log", "wb") as fh:
            try:
                rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        return rc, round(time.perf_counter() - t0, 1)

    if "micro" in parts:
        env = dict(os.environ)
        env["TRITON_CACHE_DIR"] = str(work / "triton_micro")
        rp = work / "micro.json"
        rp.unlink(missing_ok = True)
        rc, wall = proc("micro", [sys.executable, "-u", str(here / "micro.py"), "--checkout", a.checkout,
                                  "--out", str(rp)], env, 3600)
        obs["micro"] = json.loads(rp.read_text(encoding = "utf-8")) if rp.is_file() else {"ok": False}
        obs["micro"]["rc"], obs["micro"]["wall"] = rc, wall
        save()
        print("micro", rc, wall, obs["micro"].get("ok"), obs["micro"].get("error"), flush = True)

    if "e2e" in parts:
        if not base_tree or not Path(base_tree).is_dir():
            obs["verdict"] = f"no base checkout in AMD_CI_STATE_CHECKOUTS: {checkouts}"
            save()
            return 0
        arms = {"base": (base_tree, {}), "head": (a.checkout, {ZT: "1"})}

        def run(label, arm, plan):
            tree, extra = arms[arm]
            env = dict(os.environ)
            env.pop(ZT, None)
            env[RACE] = "0"
            env.update(extra)
            env["TRITON_CACHE_DIR"] = str(work / f"triton_{arm}")
            if arm == "base":
                pp = [p for p in (env.get("PYTHONPATH") or "").split(os.pathsep) if p and Path(p).resolve()
                      != Path(a.checkout).resolve()]
                env["PYTHONPATH"] = os.pathsep.join([base_tree] + pp)
                env["AMD_CI_CHECKOUT"] = base_tree
                if env.get("AMD_CI_AUDIT_DIR"):
                    aud = work / "audit_base"
                    aud.mkdir(parents = True, exist_ok = True)
                    env["AMD_CI_AUDIT_DIR"] = str(aud)
            rp = work / f"{label}.json"
            rp.unlink(missing_ok = True)
            rc, wall = proc(label, [sys.executable, "-u", str(here / "e2e.py"), "--checkout", tree, "--out", str(rp),
                                    "--label", label, "--store", "keep", "--plan", plan, "--steps", str(a.steps)],
                            env, 2700)
            rec = json.loads(rp.read_text(encoding = "utf-8")) if rp.is_file() else {"ok": False}
            rec["rc"], rec["wall_proc_s"], rec["arm"] = rc, wall, arm
            for key in ("store_at_start", "store_at_end", "keys_seen"):
                rec.pop(key, None)
            obs["runs"][label] = rec
            save()
            print(label, rc, rec.get("ok"), rec.get("load_s"), [(x.get("wall_s"), x.get("s_per_step_from3"),
                  x.get("hash")) for x in rec.get("renders", [])], rec.get("error"), flush = True)
            return rec

        for arm in ("base", "head"):
            if not run(f"warm_{arm}", arm, "1024").get("ok"):
                obs["verdict"] = f"warm {arm} failed"
                save()
                return 0
        order = ["base", "head"]
        for i in range(a.reps):
            for arm in (order if i % 2 == 0 else order[::-1]):
                run(f"r_{arm}{i + 1}", arm, "1024,1024")
    obs["verdict"] = "ok"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
