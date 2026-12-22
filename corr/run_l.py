#!/usr/bin/env python3
"""run_l.py --work DIR: head 256 WMMA flash attention causality on gfx1151 Linux, shipped r14.2 prebuilt + own build with a probe-only switch."""
import argparse, concurrent.futures as cf, glob, json, os, re, shutil, statistics, sys, tarfile
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--bench", action="store_true"); ap.add_argument("--fix", action="store_true"); a = ap.parse_args()
W = a.work; O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); py = sys.executable
S = {}
def save(): json.dump(S, open(os.path.join(O, "summary.json"), "w"), indent=1)
ex = cf.ThreadPoolExecutor(6); f = {k: ex.submit(fetch, k, os.path.join(W, "dl")) for k in (("src", "q38") if a.bench else ("src", "q354") if a.fix else ("lin", "src", "q354"))}
def pick(txt, *pat): return [l for l in txt.splitlines() if any(p in l for p in pat)]
mp = os.path.join(W, "model_probe"); shutil.copy(os.path.join(H, "model_probe"), mp); os.chmod(mp, 0o755)
def model(tag, libs, m, fa, ns, env=None):
    rc, t = run([mp, m, tag, str(fa), ns], O + "/mp_%s.log" % tag, dict({"LD_LIBRARY_PATH": libs, "PROBE_LIBS": libs}, **(env or {})), 1500)
    S["mp_" + tag] = pick(t, " n ", "MODEL_PROBE", "PROBE head", "REF"); [log(x[:260]) for x in S["mp_" + tag]]; save()
if not a.bench and not a.fix:
    ship = os.path.join(W, "ship"); os.makedirs(ship)
    with tarfile.open(f["lin"].result()) as t: t.extractall(ship)
    rc, t = run([py, os.path.join(H, "fa_probe.py"), ship, "--tag", "ship", "--out", O + "/fa_ship.json"], O + "/fa_ship.log", {"LD_LIBRARY_PATH": ship}, 2400)
    S["fa_ship"] = pick(t, "FA_PROBE"); log(*S["fa_ship"]); save()
    q4 = f["q354"].result()
    NS = "4,8,9,10,12,16,32"
    model("ship_q354_fa", ship, q4, 1, NS); model("ship_q354_nofa", ship, q4, 0, NS)
src = f["src"].result(); rc, t = run(["bash", os.path.join(H, "build_l.sh"), W, src], O + "/build.log", None, 5400); log(t[-400:])
bj = os.path.join(O, "build.json")
if rc or not os.path.exists(bj): S["build"] = "FAILED"; save(); sys.exit(3)
b = json.load(open(bj)); libs = b["bin"] + ":" + b["lib"]
if a.bench or a.fix:
    base = os.path.join(W, "bin_base"); shutil.copytree(b["bin"], base, symlinks=True)
    rc, t = run(["bash", "-c", "cd %s && git apply %s/causal_fix.patch && export PATH=%s/venv_build/bin:%s/bin:$PATH HIP_PATH=%s ROCM_PATH=%s HIP_PLATFORM=amd && cmake --build %s --target ggml-hip -j $(nproc)" % (W + "/src", H, W, os.path.dirname(b["lib"]), os.path.dirname(b["lib"]), os.path.dirname(b["lib"]), W + "/b")], O + "/build_fix.log", None, 3000)
    if rc: S["build_fix"] = "FAILED " + t[-1500:]; save(); log(S["build_fix"]); sys.exit(3)
    LB = {"wmma": (base, "1"), "tile": (base, "0"), "fix": (b["bin"], "1"), "wmma_aa": (base, "1")}
if a.fix:
    R = os.path.dirname(b["lib"]); mic = os.path.join(W, "wmma_dot")
    rc, t = run([R + "/lib/llvm/bin/clang++", "-x", "hip", "--offload-arch=gfx1151", "--rocm-path=" + R, "-O2", H + "/wmma_dot.hip", "-o", mic, "-L" + b["lib"], "-lamdhip64"], O + "/wmma_dot_build.log", None, 600)
    rc, t = run([mic], O + "/wmma_dot.log", {"LD_LIBRARY_PATH": b["lib"]}, 600); S["wmma_dot"] = pick(t, "WMMA_DOT"); [log(x) for x in S["wmma_dot"]]; save()
    q4 = f["q354"].result()
    for arm, heads in (("fix", "256,128,64,80,112"), ("wmma", "80,112")):
        d, v = LB[arm]; env = {"LD_LIBRARY_PATH": d + ":" + b["lib"], "GGML_CUDA_FA_WMMA_256": v}
        rc, t = run([py, os.path.join(H, "fa_probe.py"), d, "--tag", arm, "--heads", heads, "--out", O + "/fa_%s.json" % arm], O + "/fa_%s.log" % arm, env, 2400); S["fa_" + arm] = pick(t, "FA_PROBE"); log(*S["fa_" + arm]); save()
    d, v = LB["fix"]; rc, t = run([d + "/test-backend-ops", "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT"], O + "/ops_fix.log", {"LD_LIBRARY_PATH": d + ":" + b["lib"]}, 2400)
    S["ops_fix"] = pick(t, "tests passed") + pick(t, "FAIL")[:20]; log(*S["ops_fix"][:3]); save()
    ref = O + "/../ref_cpu.bin"
    for arm, ngl, ns in (("cpu", "0", "4"), ("wmma", "99", "4"), ("tile", "99", "4"), ("fix", "99", "4,8,9,10,12,16,24,32,48,64")):
        d, v = LB.get(arm, LB["wmma"]); rc, t = run([mp, q4, arm, "1", ns, ref], O + "/mp_ref_%s.log" % arm, {"LD_LIBRARY_PATH": d + ":" + b["lib"], "PROBE_LIBS": d, "GGML_CUDA_FA_WMMA_256": v, "PROBE_NGL": ngl}, 1500)
        S["ref_" + arm] = pick(t, "REF", " n ", "MODEL_PROBE"); [log(x[:200]) for x in S["ref_" + arm]]; save()
    log("RUN_L DONE"); sys.exit(0)
if not a.bench:
    for arm, v in (("wmma", "1"), ("tile", "0")):
        env = {"LD_LIBRARY_PATH": libs, "GGML_CUDA_FA_WMMA_256": v}
        rc, t = run([py, os.path.join(H, "fa_probe.py"), b["bin"], "--tag", arm, "--heads", "256", "--out", O + "/fa_%s.json" % arm], O + "/fa_%s.log" % arm, env, 2400)
        S["fa_" + arm] = pick(t, "FA_PROBE", "PROBE head"); log(*S["fa_" + arm]); save()
        rc, t = run([b["bin"] + "/test-backend-ops", "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT", "-p", "hsk=256"], O + "/ops_%s.log" % arm, env, 2400)
        S["ops_" + arm] = pick(t, "tests passed") + pick(t, "FAIL")[:20]; log(*S["ops_" + arm][:3]); save()
        model("own_%s_q354" % arm, libs, q4, 1, NS, {"GGML_CUDA_FA_WMMA_256": v, "PROBE_LIBS": b["bin"]})
    log("RUN_L DONE"); sys.exit(0)
q38 = f["q38"].result()
for arm in ("wmma", "tile", "fix"):
    d, v = LB[arm]; model("own_%s_q38" % arm, d + ":" + b["lib"], q38, 1, "8,10,16", {"GGML_CUDA_FA_WMMA_256": v, "PROBE_LIBS": d})
# speed: rounds rotated, A/A arm; ubatch 512 at depth 0 / 8192 / 16384, and verify-sized batches (ubatch 16)
R = {}; AR = ["wmma", "tile", "fix", "wmma_aa"]
for r in range(3):
    for arm in AR[r:] + AR[:r]:
        d, v = LB[arm]
        for nm, ar in (("ub512", ["-p", "2048", "-n", "0", "-ub", "512", "-d", "0,8192"]), ("ub16", ["-p", "128", "-n", "0", "-b", "16", "-ub", "16", "-d", "0,8192"])):
            rc, t = run([d + "/llama-bench", "-m", q38, "-ngl", "99", "-fa", "1", "-r", "2", "-o", "jsonl"] + ar, O + "/bench_%s_%s_%d.log" % (arm, nm, r), {"LD_LIBRARY_PATH": d + ":" + b["lib"], "GGML_CUDA_FA_WMMA_256": v}, 1500)
            for l in t.splitlines():
                if l.startswith("{"):
                    j = json.loads(l); R.setdefault("%s d%s" % (nm, j.get("n_depth", 0)), {}).setdefault(arm, []).append(j["avg_ts"])
    S["bench"] = {k: {x: [round(statistics.median(y), 2), [round(z, 2) for z in y]] for x, y in v.items()} for k, v in R.items()}; save()
log(json.dumps(S["bench"], indent=1)); log("RUN_L DONE")
