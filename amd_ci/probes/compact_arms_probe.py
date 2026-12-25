#!/usr/bin/env python3
"""Probe: compact_two_probe for the head tree and for copies of it, each with one of --diffs NAME,NAME (NAME.diff next to this file)."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--diffs", default="")
a, rest = ap.parse_known_args(); arms = [("main" if a.state == "base" else "B", a.checkout.resolve())]; got = dict(state=a.state, rc=0, setup=[], rows=[], handoffs=[])
for n in a.diffs.split(",") if a.state == "head" and a.diffs else []:
    w = a.out.resolve().parent / f"tree_{n}" / a.state; w.parent.mkdir(); shutil.copytree(arms[0][1], w, symlinks=True, ignore=shutil.ignore_patterns(".git", "node_modules")); subprocess.run(["git", "init", "-q"], cwd=w, check=True); subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / f"{n}.diff")], cwd=w, check=True); arms.append((n, w))
for n, t in arms:
    d = a.out.resolve().parent / f"arm_{n}"; d.mkdir(exist_ok=True); out = d / a.out.name
    subprocess.run([sys.executable, str(HERE / "compact_two_probe.py"), "--state", a.state, "--checkout", str(t), "--out", str(out), *rest]); r = json.loads(out.read_text(encoding="utf-8")) if out.exists() else dict(rc=1, setup=[f"{n}: no result"], rows=[])
    got["rc"] = max(got["rc"], r.get("rc") or 0); got["setup"] += [f"{n}: {x}" for x in r["setup"]]; got["rows"] += [dict(x, tree=n) for x in r["rows"]]
a.out.write_text(json.dumps(got, indent=1), encoding="utf-8")
