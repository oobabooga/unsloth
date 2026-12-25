#!/usr/bin/env python3
"""Probe: compact_eval_probe for several models in one job. --models REPO:FILE,REPO:FILE; the rest goes on as it is."""
import argparse, json, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--models", required=True)
a, rest = ap.parse_known_args(); got = dict(state=a.state, rc=0, setup=[], rows=[], handoffs=[])
for i, m in enumerate(a.models.split(",")):
    repo, file = m.split(":"); out = a.out.with_name(f"{a.out.stem}_m{i}.json")
    rc = subprocess.run([sys.executable, str(Path(__file__).with_name("compact_eval_probe.py")), "--state", a.state, "--checkout", a.checkout, "--out", str(out), "--repo", repo, "--file", file, *rest]).returncode
    d = json.loads(out.read_text(encoding="utf-8")) if out.exists() else dict(rc=rc or 1, setup=[f"{m}: no result"], rows=[]); got["rc"] = max(got["rc"], rc, d.get("rc") or 0); got["setup"] += d["setup"]; got["rows"] += d["rows"]
a.out.write_text(json.dumps(got, indent=1), encoding="utf-8"); a.out.with_suffix(".rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got["rows"]), encoding="utf-8")
