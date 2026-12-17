#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r45s.py --work W --os linux: o1 r45 step 1, kernel-level micro-batch sweep on gfx1151. Published b13171-mix-b01aa90 Vulkan and
ROCm assets, Qwen4-35B-A3B UD-Q4_K_XL, llama-bench -ngl 99 -fa 1 -b 2048 -ub 512,1024,2048 -p 8192 -n 0 -d 0,16384 -r 3, the
ub order rotated per pass (2 passes) so drift does not favour one micro-batch."""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import f3amd as F  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--os", required=True); a = ap.parse_args()
F.load_shas(); W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
A = F.ASSETS[a.os]; jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for k, (u, s) in A.items() if k in ("r10v", "r10")]
mj, links = F.model_jobs(W, ["q4q4"], False)
import concurrent.futures as cf
with cf.ThreadPoolExecutor(6) as ex:
    for f in [ex.submit(F.fetch, *j) for j in jobs + mj]: F.log(f.result())
for s_, d in links:
    os.makedirs(os.path.dirname(d), exist_ok=True); F.link(s_, d)
bins = {k: F.unpack(os.path.join(W, "dl", os.path.basename(A[k][0])), os.path.join(W, "bins", k)) for k in ("r10v", "r10")}
md = os.path.join(W, "m", "q4q4"); M = os.path.join(md, os.path.basename(F.MODELS["q4q4"][0][2]))
rows = []
for p, order in enumerate(("512,1024,2048", "2048,1024,512")):
    for b in ("r10v", "r10"):
        out = F.probe(b, bins[b], O)
        if not F.has_gpu(out, vk=b == "r10v"):
            F.log("NO GPU for", b); continue
        cmd = [os.path.join(bins[b], "llama-bench"), "-m", M, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", order, "-p", "8192", "-n", "0",
               "-d", "0,16384", "-r", "3", "-o", "jsonl"]
        t0 = time.time(); r = subprocess.run(cmd, capture_output=True, text=True, env=F.env_for(bins[b]), timeout=5400, encoding="utf-8", errors="replace")
        open(os.path.join(O, "bench_%s_p%d.log" % (b, p)), "w", encoding="utf-8").write(" ".join(cmd) + "\n" + r.stdout + r.stderr)
        for l in r.stdout.splitlines():
            if l.startswith("{"):
                d = json.loads(l); rows.append({"bin": b, "pass": p, "ub": d.get("n_ubatch"), "depth": d.get("n_depth"), "ts": d.get("avg_ts"), "samples": d.get("samples_ts")})
        F.log(b, "pass", p, "rc", r.returncode, "%.0f s" % (time.time() - t0), [x for x in rows if x["bin"] == b and x["pass"] == p])
json.dump(rows, open(os.path.join(O, "r45s.json"), "w"), indent=1)
print("=== R45S DONE ===", flush=True)
