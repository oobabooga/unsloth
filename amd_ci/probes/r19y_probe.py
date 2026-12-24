#!/usr/bin/env python3
"""Probe R19y: packed GGUF layers of LTX-2.5 multiplied in INT8 on a Radeon, against 16-bit, through Studio's own forward. Head tree only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); H = Path(__file__).resolve().parent / "r19y"; r = {"state": a.state, "rows": []}
if a.state != "head": r["skipped"] = "measured on the head tree only"
else:
    f = out.with_suffix(".jsonl"); e = dict(os.environ, PYTHONUTF8 = "1", PYTHONUNBUFFERED = "1")
    q = subprocess.run([sys.executable, str(H / "gguf_int8_bench.py"), "--out", str(f), "--force-arch"], cwd = Path(a.checkout).resolve() / "studio" / "backend", env = e, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace", timeout = 2400)
    print(q.stdout[-30000:], flush = True); r.update(rc = q.returncode, log = q.stdout[-12000:], rows = [json.loads(l) for l in open(f, encoding = "utf-8")] if f.exists() else [])
    r["gate"] = next((l for l in reversed(q.stdout.splitlines()) if l.startswith("GATE")), None)
out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
