#!/usr/bin/env python3
"""Dry run of the MiniMax-H3 video attention bench on one state's tree."""
import argparse, json, os, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for n in ("state", "checkout", "out"):
    ap.add_argument("--" + n, required = True)
a, _ = ap.parse_known_args()
H = Path(__file__).resolve().parent; out = Path(a.out).resolve(); w = out.parent / f"arms_{a.state}"; w.mkdir(parents = True, exist_ok = True)
tree = str(Path(a.checkout).resolve() / "studio" / "backend"); obs = {"state": a.state, "arms": {}}
only = "native,studio,flash,short,long1151" + ("" if a.state == "base" else ",_m128_n32,_m64_n64")
for tag, extra in (("tri", ["--nohip", "--only", only]), ("hip", ["--only", "native,hip"]))[: 1 if a.state == "base" else 2]:
    with open(w / f"{tag}.log", "wb") as fh:
        try:
            rc = subprocess.run([sys.executable, "-u", str(H / "kbench.py"), tree, str(w / f"{tag}.jsonl"), "--rows", "15431,16385" if tag == "tri" else "15431", "--rounds", "3", *extra], stdout = fh, stderr = subprocess.STDOUT, timeout = 2400, cwd = tree).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    obs["arms"][tag] = {"rc": rc, "tail": (w / f"{tag}.log").read_text(errors = "replace")[-1500:], "done": "KBENCH_DONE" in (w / f"{tag}.log").read_text(errors = "replace")}
out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
