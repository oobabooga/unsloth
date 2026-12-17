#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r45d.py --work W --os linux: why o1 r45's opt-in did not engage on gfx1151 Vulkan (plan-only, traced Studio planner).
Captures Qwen4 Q4 Vulkan argv with UNSLOTH_RESIDENT_UBATCH_VK_UMA unset / =1 at Auto context and at -c 65536, with every term of
the resident gate traced (trace_<label>.txt), plus the same on the HIP r10 binary."""
import argparse, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import f3amd as F  # noqa: E402
STUDIO_SHA = "c71c912fbd3376cedfe30a4599fa91d7f190bfd4"; SW = "UNSLOTH_RESIDENT_UBATCH_VK_UMA"
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--os", required=True); a = ap.parse_args()
F.load_shas(); W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
A = F.ASSETS[a.os]; jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for k, (u, s) in A.items() if k in ("r10v", "r10")]
mj, links = F.model_jobs(W, ["q4q4"], False)
import concurrent.futures as cf
with cf.ThreadPoolExecutor(6) as ex:
    fs = [ex.submit(F.fetch, *j) for j in jobs + mj]; cap = ex.submit(F.capture_python, W, O)
    for f in fs: F.log(f.result())
    cap_py, cap_gpu = cap.result()
for s_, d in links:
    os.makedirs(os.path.dirname(d), exist_ok=True); F.link(s_, d)
bins = {k: F.unpack(os.path.join(W, "dl", os.path.basename(A[k][0])), os.path.join(W, "bins", k)) for k in ("r10v", "r10")}
md = os.path.join(W, "m", "q4q4"); M = os.path.join(md, os.path.basename(F.MODELS["q4q4"][0][2]))
src = os.path.join(W, "unsloth")
subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO_SHA], check=True, timeout=900)
r = subprocess.run(["git", "-C", src, "apply", os.path.join(HERE, "r45.patch")], capture_output=True, text=True); F.log("patch rc", r.returncode, r.stderr)
res = {"torch_gpu": cap_gpu}
for b in ("r10v", "r10"):
    for ctx in ("0", "65536"):
        for t, extra in (("off", []), ("on", ["--env", SW + "=1"])):
            lab = "%s_c%s_%s" % (b, ctx, t); j = os.path.join(O, "sargv", lab + ".json"); os.makedirs(os.path.dirname(j), exist_ok=True)
            e = F.env_for(bins[b]); e["PYTHONDONTWRITEBYTECODE"] = "1"
            p = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                "--fakebin", os.path.join(bins[b], "llama-server"), "--model", M, "--ctx", ctx, "--spec", "auto", "--label", lab,
                                "--out-json", j] + extra, capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
            open(j[:-5] + ".log", "w", encoding="utf-8").write(p.stdout + p.stderr)
            av = json.load(open(j)).get("argv", []) if os.path.exists(j) else []
            ub = av[av.index("--ubatch-size") + 1] if "--ubatch-size" in av else None
            tr = os.path.join(O, "sargv", "trace_%s.txt" % lab)
            res[lab] = {"rc": p.returncode, "ubatch": ub, "lines": [x[-300:] for x in (p.stdout + p.stderr).splitlines() if "Qwen4 on GPU" in x or "ubatch" in x.lower()][-6:],
                        "trace": open(tr, encoding="utf-8").read().splitlines()[-40:] if os.path.exists(tr) else None}
            F.log(lab, json.dumps(res[lab])[:3000])
json.dump(res, open(os.path.join(O, "r45d.json"), "w"), indent=1)
print("=== R45D DONE ===", flush=True)
