#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r157ci.py: o1 r157, QUEUE_VERIFY row 182 CORRECTION on one AMD CI gfx1151 Linux runner (ROCm, Radeon 8060S).

Row 182 run 50570493411 (kld_U_db.log): with GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 (U), llama-perplexity -c 16384 --chunks 1 -b 8 -ub 8
on Qwen4-35B-A3B UD-Q4_K_XL gives PPL nan (same top p 0 %), no MTP, no server. C_db (no UMA, ub 8) = 3.937 and U_pb (ub 1024) = 3.948
are fine. summ182 mislabelled db NOT_RUN. So the managed-memory corruption lives in the 2..8-token batch regime (MTP verify batches).
This job (no llama-server: the r156 job amd-ci-r156 owns the server MTP arms) answers, in one GPU session:
  1. ppl   does U at ub 8 reproduce NaN (C8 / U8 / U8_r2 / C8_aa); then the managed-memory advice probes on U8 (NO_COARSE =
           skip hipMemAdviseSetCoarseGrain, HSA_XNACK=1, PREFLOC = hipMemAdviseSetPreferredLocation device, PREFETCH =
           hipMemPrefetchAsync to the device at allocation, HSA_ENABLE_SDMA=0 = blit-kernel copies); U at ub 4 / 2 / 1024;
           o1 r156 156a K1 (GGML_CUDA_UMA_COPY_DEFAULT=1) as ONE control arm (r156 run 50594423285: K1/K2/K3 NOT_FIXED on the
           server MTP path, off path identical)
  2. tdump tdump182 (o1 r151) at -c 16384 -b 8 -ub 8 on the same wiki tokens with perplexity's output layout (TD_OUT_FROM=8192:
           every token from n_ctx/2 requests logits): C / U / C_aa none-mode (no callback) -> first diverging call k and first
           NaN call; then every node + its non-weight sources at call k (and earlier calls while the first difference is a
           state source) for C and U -> first wrong op, classified OP / SRC_STATE / SRC_STALE + the NaN origin node (cmp157.py)
  3. probe zero-build kill switches on U at ub 8 (all together first, then one by one only when all-together fixes it):
           CUDA graphs, fusion, q8_1 reuse / producer q8_1, multi-MMVQ, shexp / mixer streams, MoE rows4 / tail / router-topk
           fusions, NO_COARSE (probe157.diff),
           plus -fa off and HSA_XNACK=1 alone
  4. regime U at ub 9 / 16 (they leave MMVQ: MMVQ_MAX_BATCH_SIZE 8) and C at ub 2 (U2's matched reference), all at -c 16384
Build: release source b13171-mix-036ab38 (r14.2, sha checked) + rel2src182.diff (tdump182) + td157.diff (TD_OUT_FROM) +
156a-uma-copy-default.patch + probe157.diff (GGML_O1_UMA_NO_COARSE / _PREFLOC / _PREFETCH), every patch sha checked; HIP
gfx1151, targets llama-perplexity + tdump182 only (if the probe knobs fail to compile, rebuilt without probe157: those arms NOT RUN). Everything new is default off: C and U on this binary are the r14.2 code paths.
KLD base = C at -b/-ub 1024 on this binary (r182: C_pb vs the CPU reference KLD 0.0215, C_db 0.0205: the ROCm C arm is a sound
reference); every arm is scored against it and judged against C8 (same batch size), see summ157.py.
  python -u r157ci.py --work DIR [--budget-min 105] [--threads 16] [--phases ppl,tdump,probe,ladder]
         dry run: --bins-hip D --model-dir D (fake157.py stand-ins), R157_CTX / R157_TD_NPROMPT shrink the sizes
Exit 0 = status + SUMMARY157.md written; 3 = VOID before any measurement.
"""
import argparse, hashlib, json, math, os, re, shutil, subprocess, sys, tarfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r182ci as R  # noqa: E402  (the r151 kit, unchanged: fetch, run, hip_env, benv, model ids)
import cmp182  # noqa: E402
import cmp157  # noqa: E402

PATCHES = [("rel2src182.diff", "d324374433abae543196a12ee9fc135e89da6d6270208357337c2a4769f3a916"),
           ("td157.diff", None), ("156a-uma-copy-default.patch", "1aad139ec909fb7e13e06e1acb350e74609f16517a179f0cbf3fec8cfe78535e"),
           ("probe157.diff", None)]  # None: checked against SHA256SUMS (written by mk157ci.sh's kit check)
UMA = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}
KC = "GGML_CUDA_UMA_COPY_DEFAULT"
CTX = os.environ.get("R157_CTX", "16384")
OUT_FROM = str(int(CTX) // 2)
NPROMPT = os.environ.get("R157_TD_NPROMPT", CTX)
SWITCHES = {"GRAPHS": {"GGML_CUDA_DISABLE_GRAPHS": "1"}, "FUSION": {"GGML_CUDA_DISABLE_FUSION": "1"},
            "Q81REUSE": {"GGML_CUDA_DISABLE_Q8_1_REUSE": "1"}, "PRODQ81": {"GGML_CUDA_DISABLE_PRODUCER_Q8_1": "1"},
            "MMVQMULTI": {"GGML_CUDA_DISABLE_MMVQ_MULTI": "1"}, "SHEXP": {"GGML_CUDA_DISABLE_SHEXP_STREAM": "1"},
            "MIXER": {"GGML_CUDA_DISABLE_MIXER_STREAM": "1"}, "NOCOARSE": {"GGML_O1_UMA_NO_COARSE": "1"},
            "ROWS4": {"GGML_CUDA_DISABLE_MOE_VEC_ROWS4": "1"}, "MOETAIL": {"GGML_CUDA_MOE_TAIL_FUSION": "0"},
            "ROUTERTOPK": {"GGML_CUDA_ROUTER_TOPK_FUSION": "0"}}
EST_PPL_MIN = 2.0   # one ub-8 pass: 73-90 s + load (r182)


def sha_ok(name):
    want = dict(PATCHES).get(name)
    if want is None:
        for ln in open(os.path.join(HERE, "SHA256SUMS"), encoding="utf-8"):
            h, f = ln.split()
            if f == name:
                want = h
    return want is not None and hashlib.sha256(open(os.path.join(HERE, name), "rb").read()).hexdigest() == want


def prepare_source(W, st, with_probe=True):
    ok, msg = R.fetch(R.SRC[0], os.path.join(W, "dl", os.path.basename(R.SRC[0])), R.SRC[1])
    if not ok:
        st["void"].append("source: %s" % msg); return None
    S = os.path.join(W, "src157" if with_probe else "src157np"); shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(os.path.join(W, "dl", os.path.basename(R.SRC[0]))) as tf:
        tf.extractall(S)
    S = os.path.join(S, os.listdir(S)[0])
    subprocess.call(["git", "-C", S, "init", "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for name, _ in PATCHES:
        if name == "probe157.diff" and not with_probe:
            continue
        if not sha_ok(name):
            st["void"].append("%s sha mismatch" % name); return None
        if R.run(["git", "-C", S, "apply", "--whitespace=nowarn", os.path.join(HERE, name)], os.path.join(R.OUT, "patch.log")):
            st["void"].append("%s does not apply" % name); return None
    return S


def build_hip(W, S, st, tag="hip157"):
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DGGML_OPENMP=OFF", "-DBUILD_SHARED_LIBS=ON",
             "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DLLAMA_FATAL_WARNINGS=OFF"]
    r = R.hip_env(W, st)
    if r is None:
        st["void"].append("no HIP toolchain"); return None
    env, extra = r
    Bd = os.path.join(W, "build_" + tag); t = time.time()
    if R.run(["cmake", "-S", S, "-B", Bd] + flags + extra, os.path.join(R.OUT, "cmake_%s.log" % tag), env=env):
        st["void"].append("cmake failed"); return None
    if R.run(["cmake", "--build", Bd, "--target", "llama-perplexity", "tdump182", "-j", str(os.cpu_count() or 16)],
             os.path.join(R.OUT, "build_%s.log" % tag), env=env):
        st.setdefault("build_failed", []).append(tag); return None
    d = os.path.join(W, "bins", tag); shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    for root, _, files in os.walk(Bd):
        for f in files:
            if ".so" in f and not os.path.exists(os.path.join(d, f)):
                shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st["build_s"] = round(time.time() - t)
    R.log("built", tag, st["build_s"], "s")
    return d


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def ppl_parse(txt):
    """like r182ci.ppl_parse, but a printed 'nan' is kept as NaN (r182's regex dropped it to None and the summary said NOT_RUN)."""
    def g(pat):
        m = re.search(pat, txt, re.M)
        return num(m.group(1)) if m else None
    F = r"([-+]?(?:nan|inf|[0-9.]+(?:e[-+]?[0-9]+)?))"
    return {"ppl": g(r"^Mean PPL\(Q\)\s*:\s*" + F), "ppl_base": g(r"^Mean PPL\(base\)\s*:\s*" + F),
            "mean_kld": g(r"^Mean\s+KLD:\s+" + F), "max_kld": g(r"^Maximum KLD:\s+" + F), "kld_999": g(r"^99\.9%\s+KLD:\s+" + F),
            "same_top_p": g(r"^Same top p:\s+" + F), "final_ppl": g(r"Final estimate: PPL = " + F),
            "uma_line": bool(re.search(R.UMA_LINE, txt)),
            "eng": (re.findall(r"copies use cudaMemcpyDefault for [a-z<>\- ]+ \(GGML_CUDA_UMA_COPY_DEFAULT=(\d)\)", txt) or [None])[0],
            "routed": max([int(x) for x in re.findall(r"(\d+) explicit-kind copies routed to cudaMemcpyDefault", txt)] or [0]),
            "ignored": "GGML_CUDA_UMA_COPY_DEFAULT ignored" in txt, "nocoarse_line": "o1 probe: GGML_O1_UMA_NO_COARSE=1" in txt,
            "probe_lines": sorted(set(re.findall(r"o1 probe: (GGML_O1_\w+)=1", txt))),
            "fault": len(re.findall(r"Memory access fault|HSA_STATUS_ERROR|illegal|Segmentation fault|GGML_ASSERT|hipError", txt)),
            "batch_line": (re.findall(r"computing over \d+ chunks, n_ctx=(\d+), batch_size=(\d+)", txt) or [None])[0]}


def jnan(d):
    """JSON-safe copy (NaN -> 'nan')."""
    if isinstance(d, dict):
        return {k: jnan(v) for k, v in d.items()}
    if isinstance(d, list):
        return [jnan(v) for v in d]
    if isinstance(d, float) and (math.isnan(d) or math.isinf(d)):
        return str(d)
    return d


def ppl_arm(st, hip, model, base, name, env, ub, extra=(), threads=16):
    lf = os.path.join(R.OUT, "ppl_%s.log" % name); t = time.time()
    fa = [] if "-fa" in extra else ["-fa", "on"]
    cmd = [os.path.join(hip, "llama-perplexity"), "-m", model, "-f", os.path.join(HERE, "wiki.test.raw"), "-c", CTX, "--chunks", "1",
           "-b", str(ub), "-ub", str(ub), "-ngl", "99", "--fit", "off", "-t", str(threads)] + fa + list(extra)
    cmd += ["--kl-divergence-base", base] + ([] if name == "BASE" else ["--kl-divergence"])
    rc = R.run(cmd, lf, env=R.benv(hip, st, env), timeout=int(60 * max(4, min(25, R.left_min(st) - 2))))
    res = dict(ppl_parse(open(lf, encoding="utf-8", errors="replace").read()), rc=rc, s=round(time.time() - t), ub=ub, env=env,
               extra=list(extra))
    st.setdefault("ppl", {})[name] = jnan(res)
    R.log("ppl", name, json.dumps(jnan({k: res[k] for k in ("ppl", "mean_kld", "same_top_p", "rc", "s", "uma_line", "eng", "routed")})))
    return res


MM_PROBES = [("P_NOCOARSE", {"GGML_O1_UMA_NO_COARSE": "1"}, True), ("P_XNACK", {"HSA_XNACK": "1"}, False),
             ("P_PREFLOC", {"GGML_O1_UMA_PREFLOC": "1"}, True), ("P_PREFETCH", {"GGML_O1_UMA_PREFETCH": "1"}, True),
             ("P_NOSDMA", {"HSA_ENABLE_SDMA": "0"}, False)]  # (name, env on top of UMA, needs probe157.diff)


def phase_ppl(W, st, hip, model, threads):
    """core repro + A/A, then the managed-memory advice probes, then the small-ubatch ladder, then 156a K1 as one control."""
    base = os.path.join(W, "kld_base157.bin")
    b = ppl_arm(st, hip, model, base, "BASE", {}, 1024, threads=threads)
    if b["rc"] or not os.path.exists(base):
        st["void"].append("no KLD base (C at ub 1024 failed)"); return None

    def go(name, env, ub, est=EST_PPL_MIN, extra=()):
        if R.left_min(st) < est + 2:
            st["not_run"].append("ppl %s: budget" % name); return None
        return ppl_arm(st, hip, model, base, name, env, ub, extra, threads)
    for name, env in (("C8", {}), ("U8", dict(UMA)), ("U8_r2", dict(UMA)), ("C8_aa", {})):
        go(name, env, 8)
    c8 = st["ppl"].get("C8")
    repro = any(cmp157.arm_class(st["ppl"].get(n), c8) in ("NAN", "BAD") for n in ("U8", "U8_r2"))
    st["repro_live"] = repro
    for name, env, needs_probe in MM_PROBES:
        if not repro:
            st["not_run"].append("ppl %s: U8 did not reproduce" % name); continue
        if needs_probe and st.get("probe_build_failed"):
            st["not_run"].append("ppl %s: probe157 build failed, knob absent" % name); continue
        go(name, dict(UMA, **env), 8)
    go("U4", dict(UMA), 4, 3.2)
    go("U2", dict(UMA), 2, 5.5)
    go("U1024", dict(UMA), 1024, 0.8)
    go("K1", dict(UMA, **{KC: "1"}), 8)  # 156a: one control only (r156 run 50594423285: NOT_FIXED on the server, off path identical)
    return base


def phase_probe(st, hip, model, base, threads):
    c8 = st["ppl"].get("C8")
    if not any(cmp157.arm_class(st["ppl"].get(n), c8) in ("NAN", "BAD") for n in ("U8", "U8_r2")):
        st["not_run"].append("probes: U8 did not reproduce (nothing to fix)"); return
    allsw = dict(UMA)
    for e in SWITCHES.values():
        allsw.update(e)
    if st.get("probe_build_failed"):
        allsw.pop("GGML_O1_UMA_NO_COARSE", None)
    todo = [("P_ALL", allsw, ()), ("P_NOFA", dict(UMA), ("-fa", "off")), ("C_NOFA", {}, ("-fa", "off"))]
    done = 0
    for name, env, extra in todo:
        if R.left_min(st) < EST_PPL_MIN + 2:
            st["not_run"].append("probe %s: budget" % name); continue
        ppl_arm(st, hip, model, base, name, env, 8, extra, threads); done += 1
    pa = st["ppl"].get("P_ALL")
    if pa and cmp157.arm_class(pa, st["ppl"].get("C8"), st["ppl"].get("C8_aa")) == "OK":
        for k, e in SWITCHES.items():
            if k == "NOCOARSE":
                continue  # its own arm in phase_ppl
            if R.left_min(st) < EST_PPL_MIN + 2:
                st["not_run"].append("probe P_%s: budget" % k); continue
            ppl_arm(st, hip, model, base, "P_" + k, dict(UMA, **e), 8, threads=threads)
    elif pa:
        st["not_run"].append("single kill switches: all of them together did not fix U8 (P_ALL), so none alone can")


def phase_ladder(st, hip, model, base, threads):
    for name, ub, est in (("U9", 9, 2.0), ("U16", 16, 1.5), ("C2", 2, 5.5)):
        if R.left_min(st) < est + 2:
            st["not_run"].append("ladder %s: budget" % name); continue
        ppl_arm(st, hip, model, base, name, dict(UMA) if name[0] == "U" else {}, ub, threads=threads)


def tdump(hip, st, model, tag, env, td, threads):
    d = os.path.join(R.OUT, "td"); os.makedirs(d, exist_ok=True)
    tok = os.path.join(d, "tok_%s.tsv" % tag); nodes = os.path.join(d, "nodes_%s.tsv" % tag)
    e = R.benv(hip, st, env)
    e.update({"TD_OUT": tok, "TD_DUMP": nodes, "TD_NPROMPT": NPROMPT, "TD_OUT_FROM": OUT_FROM, "TD_MODE": "none"}); e.update(td)
    lf = os.path.join(d, "td_%s.log" % tag); t = time.time()
    rc = R.run([os.path.join(hip, "tdump182"), "-m", model, "-f", os.path.join(HERE, "wiki.test.raw"), "-n", "0", "-c", CTX, "-b", "8",
                "-ub", "8", "-ngl", "99", "--fit", "off", "-fa", "on", "-t", str(threads)], lf, env=e,
               timeout=int(60 * max(4, min(25, R.left_min(st) - 2))))
    txt = open(lf, encoding="utf-8", errors="replace").read()
    return {"rc": rc, "s": round(time.time() - t), "tok": tok, "nodes": nodes if os.path.exists(nodes) else None,
            "uma_line": bool(re.search(R.UMA_LINE, txt)), "out_from_line": ("out_from %s" % OUT_FROM) in txt}


def phase_tdump(st, hip, model, threads):
    T = st.setdefault("tdump", {"args": ["-c", CTX, "-b", "8", "-ub", "8", "TD_OUT_FROM=" + OUT_FROM, "TD_NPROMPT=" + NPROMPT]})
    runs = {}
    for a, env in (("C", {}), ("U", dict(UMA)), ("C_aa", {})):
        if R.left_min(st) < EST_PPL_MIN + 2:
            st["not_run"].append("tdump none %s: budget" % a); return
        runs[a] = tdump(hip, st, model, "none_" + a, env, {}, threads)
    T["runs"] = {k: {kk: vv for kk, vv in v.items() if kk not in ("tok", "nodes")} for k, v in runs.items()}
    if any(r["rc"] for r in runs.values()):
        T["error"] = "tdump rc %s" % {k: v["rc"] for k, v in runs.items()}; return
    T["aa"] = cmp182.tokens(runs["C"]["tok"], runs["C_aa"]["tok"])
    T["uc"] = cmp182.tokens(runs["C"]["tok"], runs["U"]["tok"])
    T["nan_call_U"] = cmp157.first_nan_call(runs["U"]["tok"])
    T["nan_call_C"] = cmp157.first_nan_call(runs["C"]["tok"])
    R.log("tdump none A/A", T["aa"]["identical"], "U vs C", json.dumps(T["uc"])[:400], "first NaN call U", T["nan_call_U"])
    fd = T["uc"].get("first_logits_diff")
    if not fd:
        T["diverge"] = False; return
    T["diverge"] = True
    k = fd["call"]
    if T["nan_call_U"] is not None:
        k = min(k, T["nan_call_U"]["call"])
    # every node + its non-weight sources at call k; walk back while the first difference is a state source (an earlier write)
    T["calls"] = {}
    for call in range(k, max(-1, k - 4), -1):
        if R.left_min(st) < 2 * EST_PPL_MIN + 2:
            st["not_run"].append("tdump all-nodes call %d: budget" % call); break
        aa = {a: tdump(hip, st, model, "all%d_%s" % (call, a), e, {"TD_MODE": "all", "TD_SRCS": "1", "TD_CALLS": "%d:%d" % (call, call)},
                       threads) for a, e in (("C", {}), ("U", dict(UMA)))}
        if not (aa["C"]["nodes"] and aa["U"]["nodes"]):
            T["calls"][call] = {"error": "no node dump rc %s" % {a: v["rc"] for a, v in aa.items()}}; break
        r = cmp182.nodes(aa["C"]["nodes"], aa["U"]["nodes"])
        r["ops"] = cmp182.ops_histogram(aa["C"]["nodes"], aa["U"]["nodes"])
        r["nan_origin_U"] = cmp157.nan_origin(aa["U"]["nodes"])
        r["tok_this_run"] = cmp182.tokens(aa["C"]["tok"], aa["U"]["tok"])
        T["calls"][call] = r
        R.log("tdump all", call, json.dumps(r)[:700])
        src_first = r.get("class") == "SRC_STATE" or (r["nan_origin_U"] or {}).get("class") == "NAN_FROM_STATE"
        if not src_first:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--budget-min", type=float, default=105)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--phases", default="ppl,tdump,probe,ladder")
    ap.add_argument("--bins-hip"); ap.add_argument("--model-dir")
    a = ap.parse_args()
    W = os.path.abspath(a.work); R.OUT = os.path.join(W, "out"); os.makedirs(R.OUT, exist_ok=True)
    st = {"void": [], "not_run": [], "budget_min": a.budget_min, "phases": a.phases.split(","), "started": time.strftime("%F %T"),
          "ctx": CTX, "out_from": OUT_FROM}
    sf = os.path.join(R.OUT, "r157_status.json")

    def save():
        st["elapsed_min"] = round((time.time() - R.T0) / 60, 1)
        json.dump(jnan(st), open(sf, "w"), indent=1)
    mdir = a.model_dir or os.path.join(W, "m"); ready = {}

    def dl():
        for f, sha in R.MFILES[:2]:  # the two model shards; no mmproj (no server here)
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
        if S and hip is None:  # the o1 probe knobs are the only HIP code not compiled before (r182 / r156): retry without them
            st["probe_build_failed"] = True
            S2 = prepare_source(W, st, with_probe=False)
            hip = build_hip(W, S2, st, "hip157np") if S2 else None
        if hip is None:
            st["void"].append("HIP build failed (see build_*.log)")
    if th:
        th.join()
    save()
    if not ready.get("m") or not hip:
        st["void"].append("no model or no ROCm binary"); save()
        subprocess.run([sys.executable, os.path.join(HERE, "summ157.py"), R.OUT]); return 3
    model = os.path.join(mdir, os.path.basename(R.MFILES[0][0]))
    base = None
    if "ppl" in st["phases"]:
        base = phase_ppl(W, st, hip, model, a.threads); save()
    if "tdump" in st["phases"]:
        phase_tdump(st, hip, model, a.threads); save()
    if base and "probe" in st["phases"]:
        phase_probe(st, hip, model, base, a.threads); save()
    if base and "ladder" in st["phases"]:
        phase_ladder(st, hip, model, base, a.threads); save()
    if base:
        try:
            os.remove(base)
        except OSError:
            pass
    save()
    r = subprocess.run([sys.executable, os.path.join(HERE, "summ157.py"), R.OUT], capture_output=True, text=True)
    open(os.path.join(R.OUT, "summ157.log"), "w").write(r.stdout + r.stderr)
    print(r.stdout[-6000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
