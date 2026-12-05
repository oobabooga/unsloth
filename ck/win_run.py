#!/usr/bin/env python3
"""win_run.py W BIN[,BIN]: runs ctxck.py plan_amd.json once per bin (ovk / orocm), reading W/vars.txt and W/binargs.txt from win_prep.py."""
import os, subprocess, sys

W, bins = sys.argv[1], sys.argv[2].split(",")
here = os.path.dirname(os.path.abspath(__file__))
vars_ = [l.strip() for l in open(os.path.join(W, "vars.txt"), encoding="utf-8") if "=" in l and l.split("=")[0] in ("Q4", "Q38")]
bdir = dict(l.strip()[6:].split("=", 1) for l in open(os.path.join(W, "binargs.txt"), encoding="utf-8") if l.startswith("--bin="))
print("vars", vars_, "bins", bdir, flush=True)
for b in bins:
    if b not in bdir:
        print("CK missing bin", b, flush=True)
        continue
    cmd = [sys.executable, "-u", os.path.join(here, "ctxck.py"), "--plan", os.path.join(here, "plan_amd.json"), "--bin", bdir[b],
           "--text", os.path.join(here, "wiki.test.raw"), "--out", os.path.join(W, "out", b), "--vars"] + vars_
    print("CK backend", b, " ".join(cmd), flush=True)
    with open(os.path.join(W, "out", "ck_%s.log" % b), "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line); sys.stdout.flush(); lf.write(line); lf.flush()
        print("CK backend %s rc=%s" % (b, p.wait()), flush=True)
