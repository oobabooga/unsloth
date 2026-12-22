#!/usr/bin/env python3
"""run_c.py --work DIR: the RDNA3 flash attention pin and the 64-bit rope offset pin on b13171 and b13559 (gfx1151): new tests base vs fix, op tests on the fix"""
import argparse, json, os, shutil, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
W = a.work; O = W + "/out"; os.makedirs(O, exist_ok=True); S = {}
def save(): json.dump(S, open(O + "/summary.json", "w"), indent=1)
def pick(t, *p): return [l for l in t.splitlines() if any(x in l for x in p)]
for T, tag in (("13171", "b13171"), ("13559", "b13559")):
    w = W + "/" + T; os.makedirs(w); k = w + "/kit"; os.makedirs(k); shutil.copy(H + "/build_l.sh", k); shutil.copy(H + "/ctests_%s.patch" % T, k + "/probe_env.patch")
    rc, t = run(["bash", "-c", "git init -q %s/g && cd %s/g && git fetch -q --depth 1 https://github.com/ggml-org/llama.cpp refs/tags/%s && git rev-parse FETCH_HEAD && git archive --prefix=x/ FETCH_HEAD | gzip -1 > ../s.tgz" % (w, w, tag)], O + "/fetch_%s.log" % T, None, 900); log(t[:120])
    if rc: S["fetch_" + T] = "FAILED"; save(); continue
    rc, t = run(["bash", k + "/build_l.sh", w, w + "/s.tgz"], O + "/build_%s.log" % T, None, 5400); log(t[-300:]); bj = w + "/out/build.json"
    if rc or not os.path.exists(bj): S["build_" + T] = "FAILED " + t[-800:]; save(); continue
    b = json.load(open(bj)); R = os.path.dirname(b["lib"])
    def tests(arm, d):
        for src, x in (("test-flash-attn-causal", "causal"), ("test-rope-set-rows-large", "rope")):
            rc, t = run([R + "/lib/llvm/bin/clang++", "-std=c++17", "-O2", "-I" + w + "/src/ggml/include", w + "/src/tests/%s.cpp" % src if x == "causal" else H + "/%s.cpp" % src, "-o", d + "/" + x, "-L" + d, "-lggml", "-lggml-base", "-Wl,-rpath," + d, "-Wl,--allow-shlib-undefined"], O + "/cc_%s_%s_%s.log" % (T, arm, x), None, 600)
            if rc: S["cc_%s_%s_%s" % (T, arm, x)] = t[-800:]; save(); log(t[-800:]); continue
            rc, t = run([d + "/" + x], O + "/%s_%s_%s.log" % (x, T, arm), {"LD_LIBRARY_PATH": d + ":" + b["lib"]}, 1800)
            S["%s_%s_%s" % (x, T, arm)] = [rc] + pick(t, " run, ", "skipped", "mode ", "later tokens"); [log(l[:230]) for l in S["%s_%s_%s" % (x, T, arm)][1:][-8:]]; save()
    base = w + "/bin_base"; shutil.copytree(b["bin"], base, symlinks=True); tests("base", base)
    rc, t = run(["bash", "-c", "cd %s/src && git apply %s/cfix_%s.patch && export PATH=%s/venv_build/bin:%s/bin:$PATH HIP_PATH=%s ROCM_PATH=%s HIP_PLATFORM=amd && cmake --build %s/b --target ggml-hip -j $(nproc)" % (w, H, T, w, R, R, R, w)], O + "/build_fix_%s.log" % T, None, 3000)
    if rc: S["fix_" + T] = "FAILED " + t[-1500:]; save(); log(S["fix_" + T]); continue
    tests("fix", b["bin"])
    for op in ("FLASH_ATTN_EXT", "ROPE", "ROPE_SET_ROWS"):
        rc, t = run([b["bin"] + "/test-backend-ops", "test", "-b", "ROCm0", "-o", op], O + "/ops_%s_%s.log" % (T, op), {"LD_LIBRARY_PATH": b["bin"] + ":" + b["lib"]}, 2400)
        S["ops_%s_%s" % (T, op)] = pick(t, "tests passed") + pick(t, "FAIL")[:5]; log(op, *S["ops_%s_%s" % (T, op)][:3]); save()
log("RUN_C DONE")
