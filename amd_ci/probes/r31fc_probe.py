#!/usr/bin/env python3
"""Copy speed RAM to GPU on this Windows PC: alone, and beside a program that holds 37 GB of GPU memory (still, or touching it all the time)."""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r31fc"; p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args(); r = {"state": a.state, "runs": []}
def one(name, hold = 0, **env):
    e = dict(os.environ, **env); q = None; x = {"name": name}; r["runs"].append(x)
    try:
        if hold:
            b = Path(tempfile.gettempdir()) / "r31fc_beat.txt"; q = subprocess.Popen([sys.executable, "-u", str(H / "gpu_hold.py"), "--gib", str(hold), "--beat", str(b)], stdout = subprocess.PIPE, text = True, cwd = H); x["hold"] = q.stdout.readline().strip()
        s = subprocess.run([sys.executable, "-u", str(H / "copies.py")], capture_output = True, text = True, env = e, cwd = H, timeout = 1500); L = [l for l in s.stdout.splitlines() if l.startswith("ROW ")]; x["rates"] = json.loads(L[-1][4:]) if L else None; x["err"] = s.stderr[-600:] if s.returncode else None
        x["hold_alive"] = q.poll() is None if q else None
    except Exception as ex: x["err"] = repr(ex)[:400]
    finally:
        if q: q.kill(); q.wait()
    print(json.dumps(x), flush = True); Path(a.out).write_text(json.dumps(r, indent = 1)); time.sleep(3)
if a.state == "head":
    ST = dict(AMD_SERIALIZE_COPY = "3", GPU_RESOURCE_CACHE_SIZE = "64")
    one("alone, Studio's settings", **ST); one("held, Studio's settings", 37, **ST); one("alone, no SDMA", PAL_DISABLE_SDMA = "1"); one("alone, serialize only", AMD_SERIALIZE_COPY = "3"); one("alone, cache 64", GPU_RESOURCE_CACHE_SIZE = "64"); one("alone, Studio's again", **ST)
Path(a.out).write_text(json.dumps(r, indent = 1))
