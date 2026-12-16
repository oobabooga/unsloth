"""p013_probe.py --dir D --out F: 1-minute premise probe for opus-high 013-1. A 2 GiB file is uploaded to the GPU
from a MAP_PRIVATE (copy-on-write) mapping and from a MAP_SHARED read-only mapping, in separate subprocesses; each
reports its own RssAnon growth across the .to('cuda'). Observe only."""
import argparse
import json
import os
import subprocess
import sys

CHILD = r'''
import mmap, os, sys, json, numpy as np, torch
def anon():
    for l in open("/proc/self/status"):
        if l.startswith("RssAnon:"):
            return int(l.split()[1])
path, mode = sys.argv[1], sys.argv[2]
dev = os.environ.get("P013_DEV", "cuda")
sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
torch.zeros(1, device=dev); sync()
fd = os.open(path, os.O_RDONLY); n = os.fstat(fd).st_size
mm = mmap.mmap(fd, n, flags=mmap.MAP_PRIVATE if mode == "private" else mmap.MAP_SHARED,
               prot=mmap.PROT_READ | (mmap.PROT_WRITE if mode == "private" else 0))
arr = np.frombuffer(mm, dtype=np.uint8)
import warnings; warnings.simplefilter("ignore")
t = torch.from_numpy(arr)
a0 = anon(); g = t.to(dev) if dev == "cuda" else t.clone(); sync(); a1 = anon()
ok = bool(g[:1024].cpu().equal(t[:1024]))
print(json.dumps({"mode": mode, "anon_before_kib": a0, "anon_after_kib": a1, "growth_mib": (a1 - a0) / 1024,
                  "bytes": n, "ok": ok, "torch": torch.__version__, "hip": torch.version.hip,
                  "arch": torch.cuda.get_device_properties(0).gcnArchName if dev == "cuda" else dev}))
'''

ap = argparse.ArgumentParser()
ap.add_argument("--dir", required = True)
ap.add_argument("--out", required = True)
a = ap.parse_args()
os.makedirs(a.dir, exist_ok = True)
f = os.path.join(a.dir, "p013_2g.bin")
with open(f, "wb") as fh:
    chunk = os.urandom(1 << 24)
    for _ in range(128):
        fh.write(chunk)
res = {"file_bytes": os.path.getsize(f), "runs": []}
for mode in ("private", "shared", "private", "shared"):
    r = subprocess.run([sys.executable, "-c", CHILD, f, mode], capture_output = True, text = True, timeout = 300)
    line = (r.stdout.strip().splitlines() or [""])[-1]
    try:
        res["runs"].append(json.loads(line))
    except ValueError:
        res["runs"].append({"mode": mode, "rc": r.returncode, "err": (r.stderr or "")[-1500:]})
os.remove(f)
pv = [x["growth_mib"] for x in res["runs"] if x.get("mode") == "private" and "growth_mib" in x]
sh = [x["growth_mib"] for x in res["runs"] if x.get("mode") == "shared" and "growth_mib" in x]
res["private_growth_mib"], res["shared_growth_mib"] = pv, sh
res["premise_holds"] = bool(pv and sh and min(pv) > 1024 and max(sh) < 256)
with open(a.out, "w", encoding = "utf-8") as fh:
    json.dump(res, fh, indent = 1)
print("P013_PROBE", json.dumps({k: res[k] for k in ("private_growth_mib", "shared_growth_mib", "premise_holds")}))
