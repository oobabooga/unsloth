#!/usr/bin/env python3
"""Weights moved from the GPU to RAM and back while only our own process is short of memory. Fresh processes, ROCm's default against its staging setting. Head state only."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--minutes", type = float, default = 20); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "runs": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
mem = lambda: {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.startswith(("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"))}
save()
if a.state != "head": sys.exit(0)
e = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; e.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"); one = str(Path(__file__).resolve().parent / "r27fcg/one.py"); R["host"] = {**mem(), "kernel": os.uname().release, "swaps": open("/proc/swaps").read()}
try: import torch; R["versions"] = [torch.__version__, torch.version.hip]
except Exception as x: R["versions"] = str(x)
T = time.time(); n = 0
while (time.time() - T) / 60 < a.minutes and n < 45:
    m = mem(); v, arm = [("after", "plain"), ("quiet", "plain"), ("wide", "plain"), ("after", "plain"), ("quiet", "setting"), ("wide", "plain"), ("after", "setting"), ("quiet", "plain"), ("wide", "setting")][n % 9]; n += 1
    if m["SwapFree"] < 5000 or m["MemAvailable"] < 14000: R["runs"].append({"arm": arm, "skipped": m}); save(); time.sleep(30); continue
    log = out.parent / "r27fcg.log"
    with open(log, "w") as h:
        q = subprocess.Popen(["systemd-run", "--user", "--scope", "-q", "-p", "MemorySwapMax=9G", "-p", "MemoryAccounting=yes", sys.executable, one], env = dict(e, R27F_V = v, R27F_SCALE = os.environ.get("R27F_SCALE", "0.4"), **({"GPU_PINNED_MIN_XFER_SIZE": "4194304"} if arm == "setting" else {})), stdout = h, stderr = subprocess.STDOUT)
        try: q.wait(90)
        except subprocess.TimeoutExpired: q.kill(); q.wait()
    text = log.read_text(errors = "replace"); l = [x for x in text.splitlines() if x.startswith("ONE ")]; r = {"arm": arm, "v": v, "rc": q.returncode, "available_mib": m["MemAvailable"], "after": mem(), "steps": [x for x in text.splitlines() if x.startswith("STEP")], **(json.loads(l[0][4:]) if l else {"err": text[-700:]})}
    R["runs"].append(r); save(); print(json.dumps(r)[:1500], flush = True)
    if n == 9 and all("err" in x for x in R["runs"]): R["error"] = "the limited process does not run here: " + R["runs"][0]["err"]; break
R["done"] = any("rounds" in x for x in R["runs"]); save()
