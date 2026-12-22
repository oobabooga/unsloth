#!/usr/bin/env python3
import argparse, concurrent.futures as cf, json, os, shutil, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
W = a.work; O = W + "/out"; os.makedirs(O, exist_ok=True); S = {}
def save(): json.dump(S, open(O + "/summary.json", "w"), indent=1)
def pick(t, *p): return [l for l in t.splitlines() if any(x in l for x in p)]
ex = cf.ThreadPoolExecutor(3); f = {k: ex.submit(fetch, k, W + "/dl") for k in ("src", "q354")}
rc, t = run(["bash", H + "/build_v.sh", W, f["src"].result()], O + "/build.log", None, 5400); log(t[-300:])
if "BUILD_V_OK" not in t: S["build"] = "FAILED"; save(); sys.exit(3)
D = {"base": W + "/bin_base", "fix": W + "/b/bin"}; mp = W + "/model_probe"; shutil.copy(H + "/model_probe", mp); os.chmod(mp, 0o755)
q = f["q354"].result()
for arm, d in D.items():
    e = {"LD_LIBRARY_PATH": d}
    for op in ("SOFT_MAX", "ADD_RMS_NORM"):
        rc, t = run([d + "/test-backend-ops", "test", "-b", "Vulkan0", "-o", op], O + "/ops_%s_%s.log" % (arm, op), e, 1800)
        S["ops_%s_%s" % (arm, op)] = pick(t, "ggml_vulkan: 0 =", "tests passed", "FAIL", "with_fill", "NaN")[:8]; [log(x[:240]) for x in S["ops_%s_%s" % (arm, op)]]; save()
    rc, t = run([d + "/test-fusion", "--model", q, "--device", "Vulkan0", "--record", O + "/fus_%s.csv" % arm], O + "/fus_%s.log" % arm, e, 1800)
    S["fus_" + arm] = pick(open(O + "/fus_%s.csv" % arm).read() if os.path.exists(O + "/fus_%s.csv" % arm) else t[-500:], "PARTIALS", "rror"); log(S["fus_" + arm]); save()
def ref(tag, d, step, rf, env=None):
    e = dict({"LD_LIBRARY_PATH": d, "PROBE_LIBS": d, "PROBE_STEP": str(step)}, **(env or {})); rc, t = run([mp, q, tag, "1", "4", W + "/" + rf], O + "/ref_%s.log" % tag, e, 1500)
    S.setdefault("ref", []).extend(pick(t, "REF")); log(*pick(t, "REF")); save()
B, F = D["base"], D["fix"]
ref("base_step1", B, 1, "r1"); ref("base_step1_again", B, 1, "r1"); ref("fix_step1", F, 1, "r1"); ref("base_step4", B, 4, "r1"); ref("fix_step4", F, 4, "r1"); ref("base_step200", B, 200, "r1")
N = {"GGML_VK_DISABLE_FUSION": "1"}; ref("nofuse_step1", B, 1, "r2", N); ref("nofuse_step4", B, 4, "r2", N)
log("RUN_V DONE")
