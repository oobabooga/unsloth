#!/usr/bin/env python3
"""Part 1: a copy after part of a buffer went back to the kernel (holes.py), no shortage. Part 2: the first damaged cell again and again, each time in a fresh process with its own memory holder. Arms by environment."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r23u_cmp"; E = os.environ
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--holes", default = "plain,setting,buffer,plain"); p.add_argument("--seconds", default = "3"); p.add_argument("--speed", action = "store_true"); p.add_argument("--trials", default = "plain,setting,staged,down,up,locked,checked"); p.add_argument("--minutes", type = float, default = 30); p.add_argument("--start", type = int, default = 0)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "holes": [], "trials": []}
ENV = {"plain": {}, "setting": {"GPU_PINNED_MIN_XFER_SIZE": "4194304"}, "buffer": {}}
def save(): r["min"] = round((time.time() - T0) / 60, 1); out.write_text(json.dumps(r, indent = 1))
if a.state != "head": save(); sys.exit(0)
for k, arm in enumerate(x for x in a.holes.split(",") if x != "none"):
    f = out.with_name(f"holes_{k}{arm}.json"); q = subprocess.run([sys.executable, str(H / "holes.py"), "--seconds", a.seconds, "--copy", arm, "--out", str(f)], env = dict(E, **ENV[arm]), stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 900); print("== holes", arm, q.returncode, "\n" + q.stdout[-6000:], flush = True); r["holes"].append({"arm": arm, "rc": q.returncode, "tail": q.stdout[-700:] if q.returncode else "", **(json.loads(f.read_text()) if f.exists() else {"modes": []})}); save()
if a.speed or a.holes != "none":
    r["speed"] = {}
    for arm in ("plain", "setting"):
        f = out.with_name(f"speed_{arm}.json"); q = subprocess.run([sys.executable, str(H / "speed.py"), str(f), arm], env = dict(E, **ENV[arm]), stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 1500); r["speed"][arm] = json.loads(f.read_text()) if f.exists() else q.stdout[-900:]; print("SPEED", arm, q.returncode, json.dumps(r["speed"][arm]), flush = True); save()
T1 = time.time(); arms = a.trials.split(","); n = a.start
while a.minutes and (time.time() - T1) / 60 < a.minutes:
    arm = arms[n % len(arms)]; f = out.with_name(f"t{n}") / "obs_head.json"; f.parent.mkdir(exist_ok = True); q = subprocess.run([sys.executable, str(H / "r22s_move_probe.py"), "--out", str(f), "--checkout", str(a.checkout), "--rounds", "calm," + ("plain" if arm == "setting" else arm)], env = dict(E, **ENV.get(arm, {})), stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 1200)
    d = json.loads(f.read_text()) if f.exists() else {"rounds": []}; R = [{"arm": x["arm"], "low": x["low"]["available"], "swapout": x["swapout_mib"], "bad": x["bad"], **{q: x[q] for q in ("copied_again", "lock_failed", "to_ram_s", "to_card_s") if q in x}} for x in d["rounds"]]; r["trials"].append({"n": n, "arm": arm, "rc": q.returncode, "error": d.get("error"), "tail": q.stdout[-500:] if q.returncode or d.get("error") else "", "released": any(b.get("event") == "released" for b in d.get("ballast", [])), "rounds": R}); print("TRIAL", n, arm, d.get("error"), json.dumps([[x["arm"], x["low"], x["swapout"], len(x["bad"])] for x in R]), json.dumps([x["bad"][:2] for x in R if x["bad"]])[:1500], flush = True); save(); n += 1; time.sleep(2)
save(); print("DONE", r["min"], flush = True)
