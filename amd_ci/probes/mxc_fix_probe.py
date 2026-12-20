#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
"""Probe: which MXC release this checkout's Studio installer picks on this Windows box, how long the
install takes, what `wxc-exec --probe` reports, and how the Windows sandbox suites do with it.
Runs probes/mxc_fix_check.py in a fresh Studio home. CPU only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

DEPS = ["pytest<9.2", "pytest-timeout", "structlog", "filelock", "psutil", "huggingface_hub", "httpx",
        "pydantic", "fastapi", "pyjwt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform}
    if sys.platform != "win32":
        obs["error"] = "not Windows"
        args.out.write_text(json.dumps(obs), encoding = "utf-8")
        return 0
    work = Path(tempfile.mkdtemp(prefix = f"mxc-fix-{args.state}-"))
    deps = work / "deps"
    pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(deps), *DEPS],
                         capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    obs["pip_rc"] = pip.returncode
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (env.get("PYTHONPATH", ""), str(deps)) if p)
    for name in ("UNSLOTH_MXC_PIN", "UNSLOTH_MXC_BACKEND", "UNSLOTH_MXC_ALLOW_DACL_FALLBACK", "UNSLOTH_STUDIO_HOME",
                 "UNSLOTH_MXC_HOST_PREP_UAC"):
        env.pop(name, None)
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("mxc_fix_check.py")), "--repo", str(args.checkout),
           "--root", str(work / "run"), "--diag", str(Path(__file__).with_name("mxc_win_diag.py"))]
    (work / "run").mkdir()
    proc = subprocess.run(cmd, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                          env = env, timeout = 4000)
    print(proc.stdout[-8000:])
    print(proc.stderr[-4000:], file = sys.stderr)
    obs["rc"] = proc.returncode
    report = work / "run" / "select.json"
    if report.is_file():
        data = json.loads(report.read_text(encoding = "utf-8"))
        if isinstance(data.get("live_tests"), dict):
            data["live_tests"]["tail"] = data["live_tests"].get("tail", "")[-1500:]
        obs.update(data)
    else:
        obs["error"] = "no select.json: " + (proc.stdout + proc.stderr)[-1500:]
    args.out.write_text(json.dumps(obs, indent = 1, default = repr), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
