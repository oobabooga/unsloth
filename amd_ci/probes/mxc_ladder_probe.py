#!/usr/bin/env python3
"""Probe: which Microsoft MXC release this Windows box runs, and what this checkout's Studio installer picks.

Runs probes/mxc_ladder.py against the state's checkout: every state gets the `studio` arm (the checkout's own
installer choice + Studio's live sandbox probe + capability + setup plan); the head state also walks the MXC
releases one by one. CPU only; host preparation only when the job is already elevated (no UAC possible)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

DEPS = ["structlog", "filelock", "psutil", "huggingface_hub", "httpx", "pydantic", "fastapi", "pyjwt"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--versions", default = "1.3.0,1.2.0,1.1.0,1.0.1,1.0.0")
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform}
    if sys.platform != "win32":
        obs["error"] = "not Windows"
        args.out.write_text(json.dumps(obs), encoding = "utf-8")
        return 0
    work = Path(tempfile.mkdtemp(prefix = f"mxc-ladder-{args.state}-"))
    deps = work / "deps"
    pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", str(deps), *DEPS],
                         capture_output = True, text = True, encoding = "utf-8", errors = "replace")
    obs["pip_rc"] = pip.returncode
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (env.get("PYTHONPATH", ""), str(deps)) if p)
    for name in ("UNSLOTH_MXC_PIN", "UNSLOTH_MXC_BACKEND", "UNSLOTH_MXC_ALLOW_DACL_FALLBACK", "UNSLOTH_STUDIO_HOME"):
        env.pop(name, None)
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("mxc_ladder.py")), "--repo", str(args.checkout),
           "--root", str(work / "ladder"), "--versions", args.versions, "--allow-host-prep"]
    if args.state != "head":
        cmd.append("--studio-only")
    proc = subprocess.run(cmd, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                          env = env, timeout = 3000)
    print(proc.stdout)
    print(proc.stderr[-4000:], file = sys.stderr)
    obs["ladder_rc"] = proc.returncode
    obs["summary"] = [line for line in proc.stdout.splitlines() if line.startswith("MXC_LADDER")]
    report = work / "ladder" / "ladder.json"
    if report.is_file():
        data = json.loads(report.read_text(encoding = "utf-8"))
        obs["host"] = data.get("host")
        obs["repo_head"] = data.get("repo_head")
        arms = {}
        for name, arm in (data.get("arms") or {}).items():
            arms[name] = {k: v for k, v in arm.items() if not k.startswith("live:")} | {
                k: {"ok": v.get("ok"), "reason": v.get("reason")} for k, v in arm.items() if k.startswith("live:")}
            arms[name].pop("raw_probe", None)
        obs["arms"] = arms
    else:
        obs["error"] = "no ladder.json"
    args.out.write_text(json.dumps(obs, indent = 1, default = repr), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
