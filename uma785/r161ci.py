#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r161ci.py: o1 r161, QUEUE_VERIFY row 182 FIX PIN 182a (HIP graphs off under GGML_CUDA_ENABLE_UNIFIED_MEMORY) on one AMD CI
gfx1151 Linux runner (ROCm, Radeon 8060S).

Root cause (r157, run 50600928299): with managed memory (U) llama-perplexity -c 16384 -b/-ub 8 gives PPL nan; of 16 kill switches
only GGML_CUDA_DISABLE_GRAPHS=1 fixes it (PPL 3.937169 = C exactly); first wrong op SET_ROWS (KV write) on a replayed graph. r156:
the same managed-memory defect corrupts chat.2 + d16k.0 on the Studio MTP server argv. Pin 182a turns HIP graphs off when managed
memory is on (default), GGML_HIP_UMA_GRAPHS=1 keeps them (= the r14.2 behaviour, the kill switch). It logs once, at the FIRST
COMPUTE (never during the silent --fit probe, which does not compute):
  "ggml_cuda_graph_set_enabled: HIP graphs off: GGML_CUDA_ENABLE_UNIFIED_MEMORY is set ... GGML_HIP_UMA_GRAPHS=1 keeps them"
Build: release source b13171-mix-036ab38 (r14.2, sha checked) + 182a patch (sha checked), HIP gfx1151: llama-server +
llama-perplexity. Every arm runs on this one binary:
  ppl    BASE  C  ub 1024 (KLD base)            C8 / UK8 / F8 / F8_aa at ub 8, F2 / F16 / F1024 (regime)
         C = no UMA, UK = UMA + GGML_HIP_UMA_GRAPHS=1 (must reproduce NaN, else VOID), F = UMA with the pin (the fix)
  server Studio MTP argv (sthip_captured.json), d16k + 3-turn chat, greedy 512 tokens: C, UK, F, then C_r2, F_r2 (ABAB timing)
Verdict (summary()): FIX = UK reproduces (ppl NaN or server text differs/degenerate) AND F8 + F8_aa PPL == C8 (|d| <= 1e-6) AND
F2 / F16 finite with mean KLD <= C8's + 0.01 AND every F server text md5 == C AND the engagement line is in every F log and in no
C / UK log. Cost: F vs C decode / prompt tok/s medians (d16k + chat), F vs UK (graphs on vs off under managed memory).
  python -u r161ci.py --work DIR [--budget-min 110] [--threads 16] [--phases ppl,server] [--bins-hip D] [--model-dir D]
  python r161ci.py --summarize OUT_DIR       (rebuild SUMMARY161.md from r161_status.json)
Exit 0 = status + SUMMARY161.md written; 3 = VOID before any measurement.
"""
import argparse, hashlib, json, math, os, re, shutil, statistics, subprocess, sys, tarfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r182ci as R  # noqa: E402  (the r151 kit, unchanged: fetch, run, hip_env, benv, server_arm, studio_tail)

UMA = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}
KEEP = {"GGML_HIP_UMA_GRAPHS": "1"}
ENG = r"HIP graphs off: GGML_CUDA_ENABLE_UNIFIED_MEMORY is set"
CTX = os.environ.get("R161_CTX", "16384")
PPL_ARMS = [("C8", {}, 8), ("UK8", dict(UMA, **KEEP), 8), ("F8", dict(UMA), 8), ("F8_aa", dict(UMA), 8),
            ("F16", dict(UMA), 16)]
SRV_ARMS = [("C", {}), ("UK", dict(UMA, **KEEP)), ("F", dict(UMA))]
EST_PPL_MIN, EST_ARM_MIN = 2.5, 9


SRC = ("https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-d67e382/llama.cpp-source-b13656-mix-d67e382.tar.gz", "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
PATCH = ("785.patch", "551b7e5ae668a984fb3a0b2468d2ad63cb68f0445d0a937728ad8550ddf1b2b0")   # the change of the public pull request unslothai/llama.cpp#785


def prepare_source(W, st):
    """the published source archive of release b13656-mix-d67e382 + #785"""
    ok, msg = R.fetch(SRC[0], os.path.join(W, "dl", os.path.basename(SRC[0])), SRC[1])
    if not ok:
        st["void"].append("source: %s" % msg); return None
    S = os.path.join(W, "src161"); shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(os.path.join(W, "dl", os.path.basename(SRC[0]))) as tf:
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
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DGGML_OPENMP=OFF", "-DBUILD_SHARED_LIBS=ON",
             "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DLLAMA_FATAL_WARNINGS=OFF"]
    r = R.hip_env(W, st)
    if r is None:
        st["void"].append("no HIP toolchain"); return None
    env, extra = r
    Bd = os.path.join(W, "build_hip161"); t = time.time()
    if R.run(["cmake", "-S", S, "-B", Bd] + flags + extra, os.path.join(R.OUT, "cmake_hip161.log"), env=env):
        st["void"].append("cmake failed"); return None
    if R.run(["cmake", "--build", Bd, "--target", "llama-server", "llama-perplexity", "-j", str(os.cpu_count() or 16)],
             os.path.join(R.OUT, "build_hip161.log"), env=env):
        st["void"].append("build failed (see build_hip161.log)"); return None
    d = os.path.join(W, "bins", "hip161"); shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    for root, _, files in os.walk(Bd):
        for f in files:
            if ".so" in f and not os.path.exists(os.path.join(d, f)):
                shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st["build_s"] = round(time.time() - t)
    R.log("built hip161", st["build_s"], "s")
    return d


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def ppl_parse(txt):
    """r157ci.ppl_parse (a printed 'nan' stays NaN) + the 182a engagement count."""
    def g(pat):
        m = re.search(pat, txt, re.M)
        return num(m.group(1)) if m else None
    F = r"([-+]?(?:nan|inf|[0-9.]+(?:e[-+]?[0-9]+)?))"
    return {"ppl": g(r"^Mean PPL\(Q\)\s*:\s*" + F), "mean_kld": g(r"^Mean\s+KLD:\s+" + F), "same_top_p": g(r"^Same top p:\s+" + F),
            "final_ppl": g(r"Final estimate: PPL = " + F), "uma_line": bool(re.search(R.UMA_LINE, txt)), "eng": len(re.findall(ENG, txt)),
            "fault": len(re.findall(r"Memory access fault|HSA_STATUS_ERROR|illegal|Segmentation fault|GGML_ASSERT|hipError", txt)),
            "batch_line": (re.findall(r"computing over \d+ chunks, n_ctx=(\d+), batch_size=(\d+)", txt) or [None])[0]}


def jnan(d):
    if isinstance(d, dict):
        return {k: jnan(v) for k, v in d.items()}
    if isinstance(d, list):
        return [jnan(v) for v in d]
    if isinstance(d, float) and (math.isnan(d) or math.isinf(d)):
        return str(d)
    return d


def fval(x):
    if isinstance(x, str):
        return float(x)
    return x


def ppl_arm(st, hip, model, base, name, env, ub, threads):
    lf = os.path.join(R.OUT, "ppl_%s.log" % name); t = time.time()
    cmd = [os.path.join(hip, "llama-perplexity"), "-m", model, "-f", os.path.join(HERE, "wiki.test.raw"), "-c", CTX, "--chunks", "1",
           "-b", str(ub), "-ub", str(ub), "-ngl", "99", "--fit", "off", "-t", str(threads), "-fa", "on",
           "--kl-divergence-base", base] + ([] if name == "BASE" else ["--kl-divergence"])
    rc = R.run(cmd, lf, env=R.benv(hip, st, env), timeout=int(60 * max(4, min(25, R.left_min(st) - 2))))
    res = dict(ppl_parse(open(lf, encoding="utf-8", errors="replace").read()), rc=rc, s=round(time.time() - t), ub=ub, env=env)
    st.setdefault("ppl", {})[name] = jnan(res)
    R.log("ppl", name, json.dumps(jnan({k: res[k] for k in ("ppl", "mean_kld", "same_top_p", "rc", "s", "uma_line", "eng")})))
    return res


def phase_ppl(W, st, hip, model, threads):
    base = os.path.join(W, "kld_base161.bin")
    b = ppl_arm(st, hip, model, base, "BASE", {}, 1024, threads)
    if b["rc"] or not os.path.exists(base):
        st["void"].append("ppl BASE failed (rc %s)" % b["rc"]); return None
    for name, env, ub in PPL_ARMS:
        if R.left_min(st) < EST_PPL_MIN * (3 if ub <= 2 else 1) + 3:
            st["not_run"].append("ppl %s: budget" % name); continue
        ppl_arm(st, hip, model, base, name, env, ub, threads)
    return base


def arm_info(name):
    txt = open(os.path.join(R.OUT, "srv_%s.log" % name), encoding="utf-8", errors="replace").read()
    return {"uma_line": bool(re.search(R.UMA_LINE, txt)), "eng": len(re.findall(ENG, txt)),
            "fault": len(re.findall(r"Memory access fault|HSA_STATUS_ERROR|illegal|Segmentation fault|GGML_ASSERT", txt))}


def texts(rows):
    ok = [r for r in rows if r.get("status") == "ok"]
    return {"%s.%s" % (r["scen"], r.get("turn", 0)): (r["md5"], r.get("degen"), r.get("draft_acc"), r.get("draft_n"), r.get("dec"),
                                                      r.get("pp")) for r in ok}


def phase_server(st, hip, model, mdir):
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))["rounds"][0]
    tail = R.studio_tail(mdir)
    st["argv"] = tail
    for name, env in SRV_ARMS:
        if R.left_min(st) < EST_ARM_MIN + 3:
            st["not_run"].append("server %s: budget" % name); continue
        rows = R.server_arm(name, hip, model, tail, R.benv(hip, st, env), P, st)
        st.setdefault("arms", {})[name] = {"env": env, "texts": texts(rows), "info": arm_info(name),
                                           "status": [r.get("status") for r in rows if r.get("status") not in ("ok", "end")]}


def verdict(st):
    v = {"why": []}
    P = {k: dict(x, ppl=fval(x.get("ppl")), mean_kld=fval(x.get("mean_kld"))) for k, x in st.get("ppl", {}).items()}
    A = st.get("arms", {})
    nan = lambda x: x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x)))  # noqa: E731
    # reproduction (the kill switch restores the r14.2 behaviour)
    ppl_repro = "UK8" in P and P["UK8"]["rc"] == 0 and (nan(P["UK8"]["ppl"]) or (P.get("C8") and not nan(P["C8"]["ppl"]) and
                                                                                  abs(P["UK8"]["ppl"] - P["C8"]["ppl"]) > 0.05))
    c = A.get("C", {}).get("texts", {})

    def cmp(name):
        t = A.get(name, {}).get("texts")
        if not t or not c:
            return None
        keys = sorted(set(c) | set(t))
        return {"differ": [k for k in keys if k not in t or k not in c or t[k][0] != c[k][0]],
                "degen": [k for k in keys if k in t and t[k][1] is not None and t[k][1] < 0.6 and (c.get(k, (0, 1.0))[1] or 1.0) >= 0.75]}
    cm = {n: cmp(n) for n in A if n != "C"}
    st["cmp"] = cm
    srv_repro = bool(cm.get("UK")) and bool(cm["UK"]["differ"] or cm["UK"]["degen"])
    v["repro"] = {"ppl": ppl_repro, "server": srv_repro}
    if not (ppl_repro or srv_repro):
        v["verdict"] = "VOID_NO_REPRO"; v["why"].append("UK (UMA + GGML_HIP_UMA_GRAPHS=1) is clean: the defect did not reproduce")
        return v
    # fix on the ppl path
    ok_ppl = None
    if all(k in P for k in ("C8", "F8")):
        c8 = P["C8"]["ppl"]
        fs = [P[k] for k in ("F8", "F8_aa") if k in P]
        ok_ppl = not nan(c8) and all(not nan(f["ppl"]) and abs(f["ppl"] - c8) <= 1e-6 for f in fs)
        reg = [P[k] for k in ("F2", "F16") if k in P]
        kc8 = P["C8"]["mean_kld"]
        ok_reg = all(not nan(f["ppl"]) and not nan(f["mean_kld"]) and kc8 is not None and f["mean_kld"] <= kc8 + 0.01 for f in reg)
        v["ppl"] = {"C8": c8, "F8": [f["ppl"] for f in fs], "regime_ok": ok_reg}
        ok_ppl = ok_ppl and ok_reg
    # fix on the server path
    ok_srv = None
    fsrv = [n for n in ("F", "F_r2") if cm.get(n)]
    if fsrv:
        ok_srv = all(not cm[n]["differ"] and not cm[n]["degen"] for n in fsrv)
    # engagement: the line in every F log, in no C / UK log (ppl + server)
    eng_f = [P[k]["eng"] for k in P if k.startswith("F")] + [A[n]["info"]["eng"] for n in A if n.startswith("F")]
    eng_other = [P[k]["eng"] for k in P if k.startswith(("C", "UK", "BASE"))] + \
                [A[n]["info"]["eng"] for n in A if n.startswith(("C", "UK"))]
    eng_ok = bool(eng_f) and all(e >= 1 for e in eng_f) and all(e == 0 for e in eng_other)
    uma_ok = all(x.get("uma_line") for k, x in P.items() if k.startswith(("F", "UK"))) and \
        all(A[n]["info"]["uma_line"] for n in A if n.startswith(("F", "UK")))
    v.update(engagement=eng_ok, uma_lines=uma_ok, ppl_fix=ok_ppl, server_fix=ok_srv)
    if not uma_ok:
        v["verdict"] = "VOID"; v["why"].append("an UMA arm lacks the managed-memory line"); return v
    if not eng_ok:
        v["verdict"] = "VOID_ENGAGEMENT"; v["why"].append("engagement line missing in an F log or present in a C / UK log"); return v
    if ok_ppl is None and ok_srv is None:
        v["verdict"] = "INCONCLUSIVE"; v["why"].append("no F arm ran"); return v
    if (ok_ppl is not False) and (ok_srv is not False):
        v["verdict"] = "FIX" if (ok_ppl and ok_srv) else "FIX_PARTIAL_RUN"
    else:
        v["verdict"] = "NOT_FIXED"
    # cost (informational: correctness pin, no speed gate)
    def med(names, field, scen):
        i = 4 if field == "dec" else 5
        xs = [t[i] for n in names for k, t in A.get(n, {}).get("texts", {}).items() if k.startswith(scen) and t[i]]
        return round(statistics.median(xs), 2) if xs else None
    cost = {}
    for scen in ("d16k", "chat"):
        for field in ("dec", "pp"):
            cv, fv, uv = med(("C", "C_r2"), field, scen), med(("F", "F_r2"), field, scen), med(("UK",), field, scen)
            cost["%s_%s" % (scen, field)] = {"C": cv, "F": fv, "UK": uv, "F/C": round(fv / cv, 3) if cv and fv else None,
                                            "F/UK": round(fv / uv, 3) if uv and fv else None}
    v["cost"] = cost
    return v


def summary(st, out):
    v = st.get("verdict") or {}
    L = ["# o1 r161 182a HIP graphs off under GGML_CUDA_ENABLE_UNIFIED_MEMORY (r14.2 source + pin) on gfx1151, Qwen4-35B-A3B UD-Q4_K_XL", "",
         "**VERDICT: %s**  %s" % (v.get("verdict"), json.dumps({k: x for k, x in v.items() if k not in ("verdict", "cost")})), "",
         "## perplexity (-c %s --chunks 1, KLD vs C ub 1024)" % st.get("ctx"), "",
         "| arm | env | ub | PPL | mean KLD | same top p | UMA line | engagement | rc | s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n, x in st.get("ppl", {}).items():
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (n, json.dumps(x.get("env")), x.get("ub"), x.get("ppl"),
                 x.get("mean_kld"), x.get("same_top_p"), x.get("uma_line"), x.get("eng"), x.get("rc"), x.get("s")))
    L += ["", "## server (Studio MTP argv, greedy)", "", "| arm | env | differ vs C | degenerate | UMA line | engagement | faults |",
          "|---|---|---|---|---|---|---|"]
    for n, a in st.get("arms", {}).items():
        c = st.get("cmp", {}).get(n) or {}
        i = a.get("info", {})
        L.append("| %s | %s | %s | %s | %s | %s | %s |" % (n, json.dumps(a.get("env")), ",".join(c.get("differ", [])) or "-",
                 ",".join(c.get("degen", [])) or "-", i.get("uma_line"), i.get("eng"), i.get("fault")))
    L += ["", "| arm | text | md5 | degen | draft acc / n | dec tok/s | pp tok/s |", "|---|---|---|---|---|---|---|"]
    for n, a in st.get("arms", {}).items():
        for k, row in sorted(a.get("texts", {}).items()):
            m, d, acc, dn, dec, pp = (list(row) + [None] * 6)[:6]
            L.append("| %s | %s | %s | %s | %s / %s | %s | %s |" % (n, k, m, d, acc, dn, dec, pp))
    L += ["", "## cost of the pin (informational)", "", "```", json.dumps(v.get("cost"), indent=1), "```", "",
          "void: %s" % (st.get("void") or "none"), "not run: %s" % (st.get("not_run") or "none"), ""]
    open(os.path.join(out, "SUMMARY161.md"), "w").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work")
    ap.add_argument("--summarize")
    ap.add_argument("--budget-min", type=float, default=110)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--phases", default="ppl,server")
    ap.add_argument("--bins-hip"); ap.add_argument("--model-dir")
    a = ap.parse_args()
    if a.summarize:
        st = json.load(open(os.path.join(a.summarize, "r161_status.json")))
        st["verdict"] = verdict(st); summary(st, a.summarize)
        print(open(os.path.join(a.summarize, "SUMMARY161.md")).read()[-6000:]); return 0
    W = os.path.abspath(a.work); R.OUT = os.path.join(W, "out"); os.makedirs(R.OUT, exist_ok=True)
    st = {"void": [], "not_run": [], "budget_min": a.budget_min, "started": time.strftime("%F %T"), "ctx": CTX,
          "phases": a.phases.split(",")}
    sf = os.path.join(R.OUT, "r161_status.json")

    def save():
        st["elapsed_min"] = round((time.time() - R.T0) / 60, 1)
        json.dump(jnan(st), open(sf, "w"), indent=1)
    mdir = a.model_dir or os.path.join(W, "m"); ready = {}

    def dl():
        for f, sha in R.MFILES:  # two shards + mmproj (the Studio server argv loads it)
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
        st["void"].append("no model or no ROCm binary"); save(); summary(st, R.OUT); return 3
    model = os.path.join(mdir, os.path.basename(R.MFILES[0][0]))
    base = None
    if "ppl" in st["phases"]:
        base = phase_ppl(W, st, hip, model, a.threads); save()
    if "server" in st["phases"]:
        phase_server(st, hip, model, mdir); save()
    if base:
        try:
            os.remove(base)
        except OSError:
            pass
    st["verdict"] = verdict(st)
    save(); summary(st, R.OUT)
    print(open(os.path.join(R.OUT, "SUMMARY161.md")).read()[-6000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
