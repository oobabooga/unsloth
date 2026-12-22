#!/usr/bin/env python3
"""SFL stage 1a, 16-bit half, on gfx1151: which LoRA recipe lowers held-out loss in 60 steps (Qwen3-0.6B).

head = the whole successive-halving study (sfl_drive.py); base = its first run only, a cross-check that both trees train
alike. Loss only: the card may be shared, so no time or memory number from here is evidence. Observes, never judges.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_SHA = "8f3c0d39302eeae8"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--model", default = "unsloth/Qwen3-0.6B")
    ap.add_argument("--budget-min", default = "170")
    ap.add_argument("--max-run-s", default = "360")
    a = ap.parse_args()
    out = a.out.resolve()
    d = out.parent
    co = str(Path(a.checkout).resolve())
    obs: dict = {"state": a.state, "checkout": co}

    def dump():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    def sh(cmd, name, env = None, timeout = 900):
        with open(d / name, "ab") as fh:
            try:
                rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        return rc, (d / name).read_text(encoding = "utf-8", errors = "replace")

    zoo = d / "zoo_sfl"
    if not (zoo / ".git").exists():
        obs["zoo_clone"] = [sh(["git", "clone", "-q", "--filter=blob:none", "--no-checkout",
                                "https://github.com/unslothai/unsloth-zoo", str(zoo)], "zoo.log")[0],
                            sh(["git", "-C", str(zoo), "checkout", "-q", "--detach", a.zoo_sha], "zoo.log")[0]]
    env = dict(os.environ, PYTHONPATH = os.pathsep.join([co, str(zoo)]), UNSLOTH_IS_PRESENT = "1")
    data = d / "sfl_data"
    data.mkdir(exist_ok = True)
    if not (data / "finetome.json.xz").exists():
        (data / "make_data.py").write_text((HERE / "sfl_make_data.py").read_text(encoding = "utf-8"), encoding = "utf-8")
        rc, log = sh([a.python, str(data / "make_data.py")], "data.log", env)
        obs["data"] = {"rc": rc, "same_rows": DATA_SHA in log, "tail": log[-400:]}
        dump()
    cmd = [a.python, "-u", str(HERE / "sfl_drive.py"), "--model", a.model, "--load4", "0", "--out",
           str(d / f"sfl_{a.state}"), "--data", str(data / "finetome.json.xz"), "--max-workers", "1", "--timing", "0",
           "--budget-min", a.budget_min, "--max-run-s", a.max_run_s]
    if a.state != "head":
        cmd += ["--probe-only", "1"]
    rc, log = sh(cmd, f"drive_{a.state}.log", env, timeout = 60 * (float(a.budget_min) + 25))
    runs = []
    for f in sorted((d / f"sfl_{a.state}").glob("*/results.jsonl")):
        runs += [json.loads(x) for x in f.read_text(encoding = "utf-8").splitlines()]
    obs.update(drive_rc = rc, drive_log = log[-12000:], n_runs = len(runs), runs = runs)
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
