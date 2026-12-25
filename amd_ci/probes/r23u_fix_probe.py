#!/usr/bin/env python3
"""Weights card -> RAM -> card under memory pressure: how often wrong, on which way, and which of three fixes holds. Arms, each in its own process, shuffled per cycle: plain; setting (GPU_PINNED_MIN_XFER_SIZE=4194304);
buffer (one pinned 64 MiB buffer); pinned (the RAM copy lives in pinned pages); locked (the RAM copy is mlocked: never swapped); fault (planted)."""
import argparse, json, os, random, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r23u_fix"; E = os.environ; DRY = E.get("R22S_DRY")
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--arms", default = "plain,setting,buffer,pinned,locked"); p.add_argument("--block", type = float, default = 100); p.add_argument("--minutes", type = float, default = 50)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "blocks": [], "speed": []}
def save(): r["min"] = round((time.time() - T0) / 60, 1); out.write_text(json.dumps(r, indent = 1))
def work(arm, *x):
    f = out.with_name(f"w_{len(r['blocks']) + len(r['speed'])}.json"); q = subprocess.run([sys.executable, str(H / "work.py"), "--arm", arm, "--out", str(f), *x], env = dict(E, **({"GPU_PINNED_MIN_XFER_SIZE": "4194304"} if arm == "setting" else {})), stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 900); print(q.stdout[-3500:], flush = True); d = json.loads(f.read_text()) if f.exists() else {"arm": arm, "rounds": []}; d["rc"] = q.returncode; f.unlink(missing_ok = True)
    if q.returncode: d["tail"] = q.stdout[-600:]
    return d
if a.state != "head": save(); sys.exit(0)
bal = None; on = [True]
try:
    for arm in ["plain", "setting", "plain", "setting"]: r["speed"].append(work(arm, "--speed")); save()
    if not DRY:
        bs = out.with_name("ballast.jsonl"); bal = subprocess.Popen([sys.executable, str(H / "gpu_ballast.py"), "--left", "29148", "--state", str(bs)], stdout = subprocess.PIPE, text = True)
        if bal.stdout.readline().strip() != "READY": raise RuntimeError("no ballast")
    import numpy as np
    avail = lambda: next(int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    def new_hog(): n = 64 if DRY else max(0, avail() - 31300); return np.ones(n << 20, np.uint8)   # 19 GB stay once 12.3 GB are on the card
    box = [new_hog()]
    def touch():
        while on[0]:
            h = box[0]
            for o in range(0, h.size, 256 << 20): h[o:o + (256 << 20):4096] += 1; time.sleep(0.02)
            del h
            time.sleep(0.01)
    threading.Thread(target = touch, daemon = True).start(); rnd = random.Random(5); names = a.arms.split(","); c = 0
    while (time.time() - T0) / 60 < a.minutes:
        for arm in rnd.sample(names, len(names)):
            if (time.time() - T0) / 60 > a.minutes: break
            box[0] = np.ones(1, np.uint8); time.sleep(1); box[0] = new_hog(); d = work(arm, "--seconds", str(a.block)); d["cycle"] = c; r["blocks"].append(d); save()
        c += 1
    d = work("fault", "--seconds", "1"); r["blocks"].append(d); save()
except Exception as e: r["error"] = repr(e)[:800]
finally:
    on[0] = False
    if bal: r["ballast"] = [json.loads(l) for l in bs.read_text().splitlines()] if bs.exists() else []; bal.kill(); bal.wait()
save()
T = {}
for b in r["blocks"]:
    t = T.setdefault(b["arm"], [0, 0, 0, 0]); t[0] += len(b["rounds"]); t[1] += sum(bool(x["bad"]) for x in b["rounds"]); t[2] += sum(len(x["bad"]) for x in b["rounds"]); t[3] += b["rc"] != 0
print("SUMMARY arm: rounds, damaged, tensors, crashed blocks", json.dumps(T), "DONE", r["min"], r.get("error"), flush = True)
