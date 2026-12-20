#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r156ci.py: o1 r156 item 156a (GGML_CUDA_UMA_COPY_DEFAULT) on one AMD CI gfx1151 Linux runner, QUEUE_VERIFY row 182 follow-up.

Row 182 (AMD CI run 50570493411): GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 (U) breaks Qwen4-35B-A3B greedy text ONLY with MTP on the Studio
argv (2/4 texts differ, U degenerate at d16k, MTP acceptance inflated 0.33-0.39 -> 0.67-0.71); MTP off and the small argv are
identical, tdump182 (plain llama_decode, no speculative server path) never diverged, so r151's probes (incl. D2D_DEFAULT) never ran.
156a routes every explicit-kind copy in ggml-cuda (device<->device AND host<->device: the speculative checkpoint save/restore of
the recurrent state, h_nextn staging, set/get_tensor) through cudaMemcpyDefault when managed memory is on and the opt-in is set.
This job runs the question on the SERVER path where it reproduces.

Build: release source b13171-mix-036ab38 (r14.2, sha checked) + 156a patch (sha checked), HIP gfx1151: llama-server and the CPU test
test-cuda-uma-copy-kind (run here against the patched source). Arms (all on the built binary, Studio argv with MTP, d16k + 3-turn chat,
greedy, 512 tokens; rotated, repeats of the two decisive arms when budget allows):
  C     no UMA                      reference text
  U     UMA                         must reproduce (differs from C or degenerate), else VOID
  K1    UMA + COPY_DEFAULT=1        FIX if every text md5 == C, no degenerate text, engagement + routed-copy lines present
  C_K1  COPY_DEFAULT=1, no UMA      must equal C and log 'ignored' (off path proof)
  K2    UMA + COPY_DEFAULT=2        device-to-device only (attribution)
  K3    UMA + COPY_DEFAULT=3        host<->device only (attribution)
  python -u r156ci.py --work DIR [--budget-min 120] [--bins-hip D] [--model-dir D]
Exit 0 = status + SUMMARY156.md written; 3 = VOID before any measurement.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r182ci as R  # noqa: E402  (the r151 kit, unchanged: fetch, hip_env, server_arm, studio_tail, qbench prompts)

PATCH = ("156a-uma-copy-default.patch", "1aad139ec909fb7e13e06e1acb350e74609f16517a179f0cbf3fec8cfe78535e")
UMA = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}
K = "GGML_CUDA_UMA_COPY_DEFAULT"
ARMS = [("C", {}), ("U", dict(UMA)), ("K1", dict(UMA, **{K: "1"})), ("C_K1", {K: "1"}),
        ("K2", dict(UMA, **{K: "2"})), ("K3", dict(UMA, **{K: "3"}))]
REPEAT = [("U_r2", dict(UMA)), ("K1_r2", dict(UMA, **{K: "1"}))]
ENG = r"copies use cudaMemcpyDefault for ([a-z<>\- ]+) \(GGML_CUDA_UMA_COPY_DEFAULT=(\d)\)"
ROUTED = r"(\d+) explicit-kind copies routed to cudaMemcpyDefault"
IGN = r"GGML_CUDA_UMA_COPY_DEFAULT ignored: GGML_CUDA_ENABLE_UNIFIED_MEMORY is not set"
EST_ARM_MIN = 9


def prepare_source(W, st):
    ok, msg = R.fetch(R.SRC[0], os.path.join(W, "dl", os.path.basename(R.SRC[0])), R.SRC[1])
    if not ok:
        st["void"].append("source: %s" % msg); return None
    S = os.path.join(W, "src156"); shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(os.path.join(W, "dl", os.path.basename(R.SRC[0]))) as tf:
        tf.extractall(S)
    S = os.path.join(S, os.listdir(S)[0])
    subprocess.call(["git", "-C", S, "init", "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = os.path.join(HERE, PATCH[0])
    if hashlib.sha256(open(p, "rb").read()).hexdigest() != PATCH[1]:
        st["void"].append("patch sha mismatch"); return None
    if R.run(["git", "-C", S, "apply", "--whitespace=nowarn", p], os.path.join(R.OUT, "patch.log")):
        st["void"].append("patch does not apply"); return None
    return S


def build_hip(W, S, st):
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF", "-DBUILD_SHARED_LIBS=ON",
             "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DLLAMA_FATAL_WARNINGS=OFF"]
    r = R.hip_env(W, st)
    if r is None:
        return None
    env, extra = r
    Bd = os.path.join(W, "build_hip156"); t = time.time()
    if R.run(["cmake", "-S", S, "-B", Bd] + flags + extra, os.path.join(R.OUT, "cmake_hip156.log"), env=env):
        st["void"].append("cmake failed"); return None
    if R.run(["cmake", "--build", Bd, "--target", "llama-server", "test-cuda-uma-copy-kind", "-j", str(os.cpu_count() or 16)],
             os.path.join(R.OUT, "build_hip156.log"), env=env):
        st["void"].append("build failed (see build_hip156.log)"); return None
    d = os.path.join(W, "bins", "hip156"); shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    for root, _, files in os.walk(Bd):
        for f in files:
            if ".so" in f and not os.path.exists(os.path.join(d, f)):
                shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st["build_s"] = round(time.time() - t)
    # the CPU test against the patched source (exact-kind gate + source scan: every explicit kind wrapped)
    tr = subprocess.run([os.path.join(d, "test-cuda-uma-copy-kind"), os.path.join(S, "ggml", "src", "ggml-cuda")],
                        capture_output=True, text=True)
    open(os.path.join(R.OUT, "test_uma_copy_kind.log"), "w").write(tr.stdout + tr.stderr)
    st["cpu_test"] = {"rc": tr.returncode, "tail": (tr.stdout + tr.stderr)[-400:]}
    R.log("built hip156", st["build_s"], "s; cpu test rc", tr.returncode)
    return d


def arm_info(name):
    txt = open(os.path.join(R.OUT, "srv_%s.log" % name), encoding="utf-8", errors="replace").read()
    eng = re.findall(ENG, txt)
    routed = [int(x) for x in re.findall(ROUTED, txt)]
    return {"uma_line": bool(re.search(R.UMA_LINE, txt)), "eng": eng[0] if eng else None, "routed_max": max(routed) if routed else 0,
            "ignored": bool(re.search(IGN, txt)),
            "fault": len(re.findall(r"Memory access fault|HSA_STATUS_ERROR|illegal|Segmentation fault|GGML_ASSERT", txt))}


def texts(rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    return {"%s.%s" % (r["scen"], r.get("turn", 0)): (r["md5"], r.get("degen"), r.get("draft_acc"), r.get("draft_n")) for r in ok}


def verdict(st):
    A = st["arms"]
    c = A.get("C", {}).get("texts", {})
    out = {}
    if not c:
        return {"verdict": "VOID", "why": "no C texts (launch failure? see srv_C.log)"}
    bad = [n for n, a in A.items() if not a.get("texts")]
    if bad:
        st["void"].append("arms without texts: %s" % ",".join(bad))

    def cmp(name):
        a = A.get(name)
        if not a or not a.get("texts"):
            return None
        t = a["texts"]
        keys = sorted(set(c) | set(t))
        differ = [k for k in keys if k not in t or k not in c or t[k][0] != c[k][0]]
        degen = [k for k in keys if k in t and t[k][1] is not None and t[k][1] < 0.6 and (c.get(k, (0, 1.0))[1] or 1.0) >= 0.75]
        return {"compared": len(keys), "differ": differ, "degen": degen}
    for n in A:
        if n != "C":
            out[n] = cmp(n)
    st["cmp"] = out
    u = [out.get(n) for n in ("U", "U_r2") if out.get(n)]
    if not u or not any(x["differ"] or x["degen"] for x in u):
        return {"verdict": "VOID_NO_REPRO", "why": "U equals C on this runner: the defect did not reproduce, no fix can be judged"}
    if not all(A.get(n, {}).get("info", {}).get("uma_line") for n in A if n.startswith(("U", "K"))):
        return {"verdict": "VOID", "why": "an UMA arm lacks the managed-memory line"}
    off = out.get("C_K1")
    off_ok = off is not None and not off["differ"] and A["C_K1"]["info"]["ignored"] and A["C_K1"]["info"]["eng"] is None
    k1 = [n for n in ("K1", "K1_r2") if out.get(n)]
    k1_ok = bool(k1) and all(not out[n]["differ"] and not out[n]["degen"] and A[n]["info"]["eng"] and A[n]["info"]["routed_max"] > 0
                             for n in k1)
    attr = {n: (None if not out.get(n) else ("FIXES" if not out[n]["differ"] and not out[n]["degen"] else "BROKEN")) for n in ("K2", "K3")}
    if k1_ok and off_ok:
        v = "FIX"
    elif k1_ok:
        v = "FIX_OFFPATH_UNPROVEN"
    elif k1 and all(out[n]["differ"] or out[n]["degen"] for n in k1):
        v = "NOT_FIXED"
    else:
        v = "INCONCLUSIVE"
    return {"verdict": v, "off_path": off_ok, "attribution": attr}


def summary(st):
    v = st.get("verdict", {})
    L = ["# o1 r156 156a GGML_CUDA_UMA_COPY_DEFAULT on gfx1151 ROCm (r14.2 source + patch), Qwen4-35B-A3B UD-Q4_K_XL, Studio MTP argv", "",
         "**VERDICT: %s**  %s" % (v.get("verdict"), json.dumps({k: x for k, x in v.items() if k != "verdict"})), "",
         "cpu test: %s" % json.dumps(st.get("cpu_test")), "",
         "| arm | env | compared | differ vs C | degenerate | managed line | engagement | routed copies | ignored line | faults |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, a in st.get("arms", {}).items():
        c = st.get("cmp", {}).get(n) or {}
        i = a.get("info", {})
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            n, json.dumps(a.get("env")), c.get("compared", "-"), ",".join(c.get("differ", [])) or "-",
            ",".join(c.get("degen", [])) or "-", i.get("uma_line"), i.get("eng"), i.get("routed_max"), i.get("ignored"), i.get("fault")))
    L += ["", "| arm | text | md5 | degen | draft acc / n |", "|---|---|---|---|---|"]
    for n, a in st.get("arms", {}).items():
        for k, (m, d, acc, dn) in sorted(a.get("texts", {}).items()):
            L.append("| %s | %s | %s | %s | %s / %s |" % (n, k, m, d, acc, dn))
    L += ["", "void: %s" % (st["void"] or "none"), "not run: %s" % (st["not_run"] or "none"), ""]
    open(os.path.join(R.OUT, "SUMMARY156.md"), "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--budget-min", type=float, default=120)
    ap.add_argument("--bins-hip"); ap.add_argument("--model-dir")
    a = ap.parse_args()
    W = os.path.abspath(a.work); R.OUT = os.path.join(W, "out"); os.makedirs(R.OUT, exist_ok=True)
    st = {"void": [], "not_run": [], "budget_min": a.budget_min, "started": time.strftime("%F %T"), "arms": {}}
    sf = os.path.join(R.OUT, "r156_status.json")

    def save():
        st["elapsed_min"] = round((time.time() - R.T0) / 60, 1)
        json.dump(st, open(sf, "w"), indent=1)
    mdir = a.model_dir or os.path.join(W, "m"); ready = {}

    def dl():
        for f, sha in R.MFILES:
            ok, msg = R.fetch(R.HF % (R.REPO, R.REV, f), os.path.join(mdir, os.path.basename(f)), sha)
            R.log("model", f, ok, msg)
            if not ok:
                st["void"].append("model %s: %s" % (f, msg)); return
        ready["m"] = True
    th = None
    if a.model_dir:
        ready["m"] = True
    else:
        th = threading.Thread(target=dl, daemon=True); th.start()
    hip = a.bins_hip
    if not hip:
        S = prepare_source(W, st)
        hip = build_hip(W, S, st) if S else None
    if th:
        th.join()
    save()
    if not ready.get("m") or not hip:
        st["void"].append("no model or no ROCm binary"); save(); summary(st); return 3
    model = os.path.join(mdir, os.path.basename(R.MFILES[0][0]))
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))["rounds"][0]
    tail = R.studio_tail(mdir)
    st["argv"] = tail
    for name, env in ARMS + REPEAT:
        if R.left_min(st) < EST_ARM_MIN + 3:
            st["not_run"].append("arm %s: budget" % name); continue
        rows = R.server_arm(name, hip, model, tail, R.benv(hip, st, env), P, st)
        st["arms"][name] = {"env": env, "texts": texts(rows), "info": arm_info(name),
                            "status": [r.get("status") for r in rows if r.get("status") not in ("ok",)]}
        save()
    st["verdict"] = verdict(st)
    save(); summary(st)
    print(open(os.path.join(R.OUT, "SUMMARY156.md")).read()[-6000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
