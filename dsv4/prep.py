#!/usr/bin/env python3
"""prep.py WORK: check each dsv4/bins/<name>.zip against bins.json (sha256) and unzip it flat to WORK/bins/<name>. Exit 1 on any mismatch."""
import hashlib, json, os, sys, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
W = sys.argv[1]
meta = json.load(open(os.path.join(HERE, "bins", "bins.json"), encoding="utf-8"))
bad = 0
for name, m in meta.items():
    z = os.path.join(HERE, "bins", name + ".zip")
    h = hashlib.sha256(open(z, "rb").read()).hexdigest()
    ok = h == m["sha256"]
    print(name, m["asset"], m.get("tag"), "sha256", h, "ok" if ok else "MISMATCH want %s" % m["sha256"], flush=True)
    if not ok:
        bad += 1; continue
    d = os.path.join(W, "bins", name); os.makedirs(d, exist_ok=True)
    zipfile.ZipFile(z).extractall(d)
    print(" ->", d, len(os.listdir(d)), "files; llama-server.exe", os.path.exists(os.path.join(d, "llama-server.exe")), flush=True)
    bad += not os.path.exists(os.path.join(d, "llama-server.exe"))
sys.exit(1 if bad else 0)
