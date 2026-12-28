#!/usr/bin/env python3
"""Probe: the documented Claude Desktop steps in a throwaway container on this machine, with a real model on
the GPU. Runs once, for the head state. Nothing is installed on the machine itself."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

NAME = "ws162-live-claude"
PROMPT = "Explain%20mixture-of-experts%20models%20in%20three%20short%20points"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--model", default = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL")
    a, _ = ap.parse_known_args()
    obs = {"state": a.state}
    if a.state == "base":
        obs["note"] = "not run for base"
    else:
        files = Path(__file__).resolve().parent.parent / "files"
        pics = a.out.resolve().parent / "live"
        pics.mkdir(parents = True, exist_ok = True)
        cmd = ["docker", "run", "--rm", "--name", NAME, "--shm-size", "1g", "--device", "/dev/kfd", "--device", "/dev/dri"]
        cmd += ["-e", f"MODEL={a.model}", "-e", f"PROMPT={PROMPT}", "-v", f"{files}:/files:ro", "-v", f"{pics}:/out"]
        cmd += ["ubuntu:24.04", "bash", "/files/live_root.sh"]
        with open(pics / "run.log", "wb") as log:
            try:
                obs["rc"] = subprocess.run(cmd, stdout = log, stderr = log, timeout = 6000).returncode
            except subprocess.TimeoutExpired:
                obs["rc"] = "timeout"
                subprocess.run(["docker", "rm", "-f", NAME])
        text = (pics / "run.log").read_text("utf-8", "replace")
        print(text[-6000:])
        obs["log"] = [x for x in text.splitlines() if x.startswith("LIVE") or ": OK" in x or "FAILED" in x]
        obs["pictures"] = sorted(p.name for p in pics.glob("*.png"))
    a.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
