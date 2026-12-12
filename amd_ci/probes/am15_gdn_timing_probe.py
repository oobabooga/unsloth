#!/usr/bin/env python3
"""Probe: GDN toy layer step medians on gfx1151, two fresh processes (A/A) per state. Observes only."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    args, _ = ap.parse_known_args()
    obs = {"state": args.state, "checkout": str(Path(args.checkout).resolve()), "runs": []}
    script = Path(__file__).with_name("am15_gdn_time.py")
    for i in range(2):
        out = args.out.resolve().with_name(f"{args.out.stem}.run{i}.json")
        p = subprocess.run([sys.executable, str(script), str(out)], cwd = os.environ.get("RUNNER_TEMP") or None,
                           capture_output = True, text = True, timeout = 2400)
        run = {"rc": p.returncode, "stderr_tail": p.stderr[-1500:]}
        if out.exists():
            run.update(json.loads(out.read_text()))
        obs["runs"].append(run)
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
