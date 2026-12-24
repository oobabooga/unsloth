#!/usr/bin/env python3
"""Four pictures in one request against four requests, one sd.cpp Vulkan server on gfx1151 (probes/cardsplit/split2.py). Base runs it; head repeats the result."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; a, _ = p.parse_known_args()
out = Path(a.out).resolve(); share = Path(os.environ.get("RUNNER_TEMP", "/tmp")).resolve() / "cardsplit"; share.mkdir(parents=True, exist_ok=True); keep = share / "result.json"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else json.dumps({"runs": []})); sys.exit(0)
env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; env.update(TMPDIR=str(share), PYTHONUTF8="1")
log = []; rc = {}
for m in ("zimage", "klein3"):
    q = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve().parent / "cardsplit" / "split2.py"), "vulkan", m], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for x in q.stdout: log.append(x.rstrip()); print(x, end="", flush=True)
    rc[m] = q.wait()
runs = [x for x in log if x.startswith("R19N")]
keep.write_text(json.dumps({"rc": rc, "runs": runs, "tail": log[-25:]})); out.write_text(keep.read_text())
