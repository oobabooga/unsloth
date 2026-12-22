#!/usr/bin/env python3
"""unslothai/llama.cpp#785 on gfx1151: HIP graphs off under GGML_CUDA_ENABLE_UNIFIED_MEMORY.

Follow-up run: is 1-token graph replay correct under unified memory, and what does a narrower gate cost?
Builds two binaries for HIP gfx1151: F = the PR head, N = the PR head + ci/narrow.patch (under UMA, graphs only for
1-token batches: off when any SET_ROWS writes more than one row).
  ppl    llama-perplexity -c 16384 --chunks 1, KLD vs C at ub 1024: ub 1 for C / UK / N, ub 2 and 8 for C / N, ub 1024 N
  bench  llama-bench -p 0 -n 128 -d 0,8192 -r 5, C / F / N / UK in 4 rotated rounds, then a C / C A/A pair
  grep   'HIP graphs off' in every log (expected in F and N only)
Arms: C = no UMA; UK = UMA + GGML_HIP_UMA_GRAPHS=1 (graphs kept); F = UMA (this PR); N = UMA (narrow gate).
Writes OUT/results.csv, OUT/SUMMARY.md, OUT/status.json and one log per run.
"""
import csv, hashlib, json, os, platform, re, shutil, statistics, subprocess, sys, threading, time, urllib.request

PR, SHA = "785", "b98641bf0250da3d6ef11a743a09f3a6f784bfe8"
REPO_URL = "https://github.com/unslothai/llama.cpp"
HF_REPO, HF_REV = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
MFILES = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
          ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")]
WIKI = ("https://raw.githubusercontent.com/oobabooga/unsloth/4908a0c9bb53547b8d96e02a530fcf274c7fc4e7/r161/wiki.test.raw",
        "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08")
THEROCK_IDX = "https://repo.amd.com/rocm/whl/gfx1151/"
MODEL_NAME = "Qwen4-35B-A3B UD-Q4_K_XL"
UMA = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}
ARMS = {"C": {}, "UK": dict(UMA, GGML_HIP_UMA_GRAPHS="1"), "F": dict(UMA), "N": dict(UMA)}
BIN = {"C": "F", "UK": "F", "F": "F", "N": "N"}
ENG = r"HIP graphs off"
THREADS = 16
BINS = {}

W = os.path.abspath(sys.argv[1]); OUT = os.path.join(W, "out"); os.makedirs(OUT, exist_ok=True)
T0 = time.time()
st = {"pr": PR, "sha": SHA, "void": [], "ppl": {}, "bench": [], "eng": {}}


def log(*a):
    print("[%6.1f min]" % ((time.time() - T0) / 60), *a, flush=True)


def save():
    json.dump(st, open(os.path.join(OUT, "status.json"), "w"), indent=1, default=str)


def run(cmd, logf, env=None, timeout=None, cwd=None, stdout_file=None):
    with open(logf, "a", encoding="utf-8", errors="replace") as lf:
        lf.write("$ %s\n" % " ".join(cmd)); lf.flush()
        so = open(stdout_file, "w") if stdout_file else lf
        try:
            return subprocess.run(cmd, stdout=so, stderr=lf, env=env, timeout=timeout, cwd=cwd).returncode
        except subprocess.TimeoutExpired:
            lf.write("TIMEOUT %s s\n" % timeout); return 124
        except OSError as e:
            lf.write("OSError %s\n" % e); return 127
        finally:
            if stdout_file:
                so.close()


def fetch(url, dest, sha):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for _ in range(6):
        try:
            h = hashlib.sha256(); n = 0
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, \
                    open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() == sha:
                return True, "SHA_OK %.2f GB" % (n / 1e9)
            last = "SHA_BAD %s" % h.hexdigest()
        except Exception as e:  # noqa: BLE001
            last = "%s: %s" % (type(e).__name__, e)
        time.sleep(10)
    return False, last


def host():
    gpu = "?"
    for r in ("rocminfo", "/opt/rocm/bin/rocminfo"):
        try:
            t = subprocess.run([r], capture_output=True, text=True, timeout=60).stdout
            m = re.findall(r"Marketing Name:\s*(.+)", t)
            g = [x.strip() for x in m if "Radeon" in x or "gfx" in x]
            if g:
                gpu = "%s (gfx1151)" % g[0]; break
        except Exception:  # noqa: BLE001
            pass
    osr = "Linux"
    try:
        osr = re.search(r'PRETTY_NAME="([^"]+)"', open("/etc/os-release").read()).group(1)
    except Exception:  # noqa: BLE001
        pass
    return {"machine": "AMD DevLab %s" % (os.environ.get("RUNNER_NAME") or platform.node()),
            "os": "%s, kernel %s" % (osr, platform.release()), "gpu": gpu}


def hip_env():
    env = dict(os.environ)
    if os.path.exists("/opt/rocm/lib/llvm/bin/clang++") and os.path.exists("/opt/rocm/lib/cmake/hip"):
        R, llvm = "/opt/rocm", "/opt/rocm/lib/llvm/bin"; st["rocm"] = {"kind": "opt", "root": R}
    else:
        vd = os.path.join(W, "venv_rocm"); py = os.path.join(vd, "bin", "python")
        if not os.path.exists(py):
            subprocess.run([sys.executable, "-m", "venv", vd], timeout=600)
        r = subprocess.run([py, "-m", "pip", "install", "-q", "--index-url", THEROCK_IDX, "rocm[libraries,devel]"],
                           capture_output=True, text=True, timeout=3000)
        open(os.path.join(OUT, "pip_rocm.log"), "w").write(r.stdout[-8000:] + r.stderr[-8000:])
        rs = os.path.join(vd, "bin", "rocm-sdk")
        subprocess.run([rs, "init"], capture_output=True, timeout=1200)
        R = subprocess.run([rs, "path", "--root"], capture_output=True, text=True).stdout.strip()
        if not R or not os.path.exists(os.path.join(R, "lib", "llvm", "bin", "clang++")):
            return None
        llvm = os.path.join(R, "lib", "llvm", "bin"); st["rocm"] = {"kind": "therock-pip", "root": R}
    for f in (os.path.join(R, "bin", "hipconfig"),):
        try:
            st["rocm"]["hip_version"] = subprocess.run([f, "--version"], capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception:  # noqa: BLE001
            pass
    env.update(HIP_PATH=R, ROCM_PATH=R, HIP_PLATFORM="amd", PATH=os.path.join(R, "bin") + ":" + llvm + ":" + env.get("PATH", ""))
    for root, _, files in os.walk(R):
        if "ocml.bc" in files:
            env["HIP_DEVICE_LIB_PATH"] = root; break
    return env, ["-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DCMAKE_PREFIX_PATH=" + R,
                 "-DCMAKE_C_COMPILER=" + os.path.join(llvm, "clang"), "-DCMAKE_CXX_COMPILER=" + os.path.join(llvm, "clang++"),
                 "-DCMAKE_HIP_COMPILER=" + os.path.join(llvm, "clang++")]


def build(tag, patch=None):
    S = os.path.join(W, "src" + tag); shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    gl = os.path.join(OUT, "git.log")
    for c in (["git", "init", "-q"], ["git", "fetch", "-q", "--depth", "1", REPO_URL, SHA], ["git", "checkout", "-q", "FETCH_HEAD"]):
        if run(c, gl, cwd=S):
            st["void"].append("source fetch failed: %s" % " ".join(c)); return None
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=S, capture_output=True, text=True).stdout.strip()
    st["built_sha"] = head
    if head != SHA or "disable_due_to_uma" not in open(os.path.join(S, "ggml/src/ggml-cuda/graph.cuh")).read():
        st["void"].append("checkout is not the PR head (%s)" % head); return None
    if patch:
        if run(["git", "apply", "--index", patch], gl, cwd=S):
            st["void"].append("patch %s did not apply" % patch); return None
        st["patched_" + tag] = subprocess.run(["git", "diff", "--cached", "--stat"], cwd=S, capture_output=True, text=True).stdout
    r = hip_env()
    if r is None:
        st["void"].append("no HIP toolchain"); return None
    env, extra = r
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_TESTS=OFF",
             "-DGGML_OPENMP=OFF", "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
             "-DLLAMA_FATAL_WARNINGS=OFF"]
    Bd = os.path.join(W, "build" + tag); t = time.time()
    if run(["cmake", "-S", S, "-B", Bd] + flags + extra, os.path.join(OUT, "cmake%s.log" % tag), env=env):
        st["void"].append("cmake failed"); return None
    if run(["cmake", "--build", Bd, "--target", "llama-perplexity", "llama-bench", "-j", str(os.cpu_count() or 16)],
           os.path.join(OUT, "build%s.log" % tag), env=env):
        st["void"].append("build failed (see build.log)"); return None
    d = os.path.join(W, "bins" + tag); shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    for root, _, files in os.walk(Bd):
        for f in files:
            if ".so" in f and not os.path.exists(os.path.join(d, f)):
                shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st["build_s_" + tag] = round(time.time() - t); log("built", tag, "in", st["build_s_" + tag], "s")
    return d


def benv(d, extra):
    e = dict(os.environ)
    libs = [d] + ([os.path.join(st["rocm"]["root"], "lib")] if st.get("rocm") else [])
    libs += [p for p in ("/opt/rocm/lib", "/opt/rocm/lib/llvm/lib") if os.path.isdir(p)]
    e["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [e.get("LD_LIBRARY_PATH", "")])
    for k in ("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "GGML_HIP_UMA_GRAPHS", "GGML_CUDA_DISABLE_GRAPHS"):
        e.pop(k, None)
    e.update(extra)
    return e


def grep(path, name):
    txt = open(path, encoding="utf-8", errors="replace").read()
    st["eng"][name] = {"warn": len(re.findall(ENG, txt)),
                       "fault": len(re.findall(r"Memory access fault|HSA_STATUS_ERROR|Segmentation fault|GGML_ASSERT|hipError", txt))}
    return txt


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def ppl(bins, model, wiki, base, name, arm, ub, kld):
    lf = os.path.join(OUT, "ppl_%s.log" % name); t = time.time()
    bins = BINS[BIN[arm]]
    cmd = [os.path.join(bins, "llama-perplexity"), "-m", model, "-f", wiki, "-c", "16384", "--chunks", "1", "-b", str(ub), "-ub", str(ub),
           "-ngl", "99", "--fit", "off", "-t", str(THREADS), "-fa", "on", "--kl-divergence-base", base] + (["--kl-divergence"] if kld else [])
    rc = run(cmd, lf, env=benv(bins, ARMS[arm]), timeout=60 * 60)
    txt = grep(lf, "ppl_" + name)
    F = r"([-+]?(?:nan|inf|[0-9.]+(?:e[-+]?[0-9]+)?))"
    g = lambda p: (lambda m: num(m.group(1)) if m else None)(re.search(p, txt, re.M | re.I))  # noqa: E731
    res = {"arm": arm, "ub": ub, "rc": rc, "s": round(time.time() - t), "ppl": g(r"^Mean PPL\(Q\)\s*:\s*" + F) or g(r"Final estimate: PPL = " + F),
           "mean_kld": g(r"^Mean\s+KLD:\s+" + F) if kld else None, "same_top_p": g(r"^Same top p:\s+" + F) if kld else None}
    st["ppl"][name] = res; log("ppl", name, json.dumps(res, default=str)); save()
    return res


def bench(bins, model, name, arm, rnd):
    lf = os.path.join(OUT, "bench_%s.log" % name); jf = os.path.join(OUT, "bench_%s.json" % name)
    bins = BINS[BIN[arm]]
    cmd = [os.path.join(bins, "llama-bench"), "-m", model, "-p", "0", "-n", "128", "-d", "0,8192", "-r", "5", "-ngl", "99",
           "-fa", "1", "-t", str(THREADS), "-o", "json", "-v"]
    rc = run(cmd, lf, env=benv(bins, ARMS[arm]), timeout=40 * 60, stdout_file=jf)
    grep(lf, "bench_" + name)
    try:
        rows = json.load(open(jf))
    except Exception as e:  # noqa: BLE001
        rows = []; log("bench json unreadable", name, e)
    for r in rows:
        st["bench"].append({"name": name, "arm": arm, "round": rnd, "rc": rc, "depth": r.get("n_depth"), "n_gen": r.get("n_gen"),
                            "avg_ts": r.get("avg_ts"), "stddev_ts": r.get("stddev_ts"), "samples_ts": r.get("samples_ts")})
    log("bench", name, rc, [(r.get("n_depth"), round(r.get("avg_ts", 0), 2)) for r in rows]); save()


def summarize(h):
    rows, L = [], []
    base = [PR, h["machine"], h["os"], h["gpu"], MODEL_NAME]

    def add(test, arm, metric, value, unit):
        rows.append(base + [test, arm, metric, value, unit, SHA])
    L += ["# llama.cpp#785 ub 1 + narrow gate on %s, %s, %s" % (h["gpu"], h["os"], h["machine"]), "",
          "head %s (built %s), ROCm %s, build F %ss N %ss" % (SHA, st.get("built_sha"), json.dumps(st.get("rocm")), st.get("build_s_F"), st.get("build_s_N")),
          "void: %s" % (st["void"] or "none"), "", "## 1. perplexity -c 16384 --chunks 1, KLD vs C ub 1024", "",
          "| run | arm | ub | PPL | mean KLD | same top p | rc | s |", "|---|---|---|---|---|---|---|---|"]
    for n, r in st["ppl"].items():
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (n, r["arm"], r["ub"], r["ppl"], r["mean_kld"], r["same_top_p"], r["rc"], r["s"]))
        test = "ppl_c16384_ub%s%s" % (r["ub"], "_kldbase" if n == "BASE" else "")
        add(test, r["arm"], "ppl", r["ppl"], "ppl")
        if r["mean_kld"] is not None or n != "BASE":
            add(test, r["arm"], "mean_kld", r["mean_kld"], "nats")
            add(test, r["arm"], "same_top_p", r["same_top_p"], "%")
        add(test, r["arm"], "rc", r["rc"], "exit")
    P = st["ppl"]
    chk = []
    for x, y in (("UK1", "C1"), ("N1", "C1"), ("N2", "C2"), ("N8", "C8")):
        if x in P and y in P:
            chk.append("%s PPL == %s: %s (%s vs %s; KLD %s vs %s)" % (x, y, P[x]["ppl"] == P[y]["ppl"], P[x]["ppl"], P[y]["ppl"],
                                                                     P[x]["mean_kld"], P[y]["mean_kld"]))
    L += [""] + ["- " + c for c in chk]

    L += ["", "## 2. decode, llama-bench -p 0 -n 128 -d 0,8192 -r 5 (tok/s)", "",
          "Per-run averages (5 reps each), in run order:", "", "| run | arm | round | d0 | d8192 |", "|---|---|---|---|---|"]
    by = {}
    for b in st["bench"]:
        by.setdefault(b["name"], {})[b["depth"]] = b
    for n, d in by.items():
        a = next(iter(d.values()))
        L.append("| %s | %s | %s | %s | %s |" % (n, a["arm"], a["round"], *(round(d[k]["avg_ts"], 2) if k in d else "-" for k in (0, 8192))))
    L += ["", "Pooled over the 4 rounds (20 samples per arm and depth); spread = min..max of the 3 round means:", "",
          "| depth | arm | median tok/s | min..max sample | round means | spread % | vs C |", "|---|---|---|---|---|---|---|"]
    med = {}
    for depth in (0, 8192):
        for arm in ("C", "F", "N", "UK"):
            bs = [b for b in st["bench"] if b["arm"] == arm and b["depth"] == depth and b["round"] in (1, 2, 3, 4) and b["samples_ts"]]
            if not bs:
                continue
            xs = [x for b in bs for x in b["samples_ts"]]
            rm = [b["avg_ts"] for b in bs]
            m = statistics.median(xs); med[(depth, arm)] = m
            sp = 100 * (max(rm) - min(rm)) / m
            ratio = m / med[(depth, "C")] if (depth, "C") in med else None
            L.append("| %s | %s | %.2f | %.2f..%.2f | %s | %.1f | %s |" % (depth, arm, m, min(xs), max(xs), ", ".join("%.2f" % x for x in rm), sp,
                                                                       "%.3f" % ratio if ratio else "-"))
            t = "tg128_d%s" % depth
            add(t, arm, "median", round(m, 3), "tok/s"); add(t, arm, "min", round(min(xs), 3), "tok/s")
            add(t, arm, "max", round(max(xs), 3), "tok/s"); add(t, arm, "round_spread", round(sp, 2), "%")
            add(t, arm, "n_samples", len(xs), "count")
            if ratio:
                add(t, arm, "ratio_vs_C", round(ratio, 4), "x")
    L += ["", "A/A (C then C, after the 3 rounds): the noise floor for one-run comparisons", "", "| depth | C_aa1 | C_aa2 | aa2/aa1 |", "|---|---|---|---|"]
    for depth in (0, 8192):
        a = [b for b in st["bench"] if b["name"] in ("C_aa1", "C_aa2") and b["depth"] == depth and b["samples_ts"]]
        if len(a) == 2:
            m1, m2 = (statistics.median(b["samples_ts"]) for b in a)
            L.append("| %s | %.2f | %.2f | %.4f |" % (depth, m1, m2, m2 / m1))
            t = "tg128_d%s_aa" % depth
            add(t, "C", "median_aa1", round(m1, 3), "tok/s"); add(t, "C", "median_aa2", round(m2, 3), "tok/s")
            add(t, "C", "aa_ratio", round(m2 / m1, 4), "x")
    L += ["", "## 3. warning line '%s' per log (expected: F and N only)" % ENG, "", "| log | arm | warn lines | faults | as expected |",
          "|---|---|---|---|---|"]
    bad = []
    for n, e in st["eng"].items():
        arm = (st["ppl"].get(n[4:], {}) or {}).get("arm") if n.startswith("ppl_") else \
            next((b["arm"] for b in st["bench"] if "bench_" + b["name"] == n), None)
        if arm is None:
            arm = re.sub(r"\d.*|_.*", "", n.split("_", 1)[1])
        ok = (e["warn"] >= 1) == (arm in ("F", "N"))
        if not ok:
            bad.append(n)
        L.append("| %s | %s | %s | %s | %s |" % (n, arm, e["warn"], e["fault"], "yes" if ok else "**NO**"))
        add("log_grep_" + n, arm, "warn_lines", e["warn"], "count")
    L += ["", "warning line placement: %s" % ("as expected (F and N only)" if not bad else "UNEXPECTED in " + ", ".join(bad))]
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["pr", "machine", "os", "gpu", "model", "test", "arm", "metric", "value", "unit", "sha"]); w.writerows(rows)
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


def main():
    h = host(); st["host"] = h; log("host", h)
    mdir = os.path.join(W, "m"); ready = {}

    def dl():
        hf = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        for f, sha in MFILES:
            ok, msg = fetch("%s/%s/resolve/%s/%s" % (hf, HF_REPO, HF_REV, f), os.path.join(mdir, os.path.basename(f)), sha)
            if not ok and hf != "https://huggingface.co":
                ok, msg = fetch("https://huggingface.co/%s/resolve/%s/%s" % (HF_REPO, HF_REV, f), os.path.join(mdir, os.path.basename(f)), sha)
            log("model", f, ok, msg)
            if not ok:
                st["void"].append("model %s: %s" % (f, msg)); return
        ready["m"] = True
    th = threading.Thread(target=dl, daemon=True); th.start()
    wiki = os.path.join(W, "wiki.test.raw")
    ok, msg = fetch(WIKI[0], wiki, WIKI[1])
    if not ok:
        st["void"].append("wiki.test.raw: %s" % msg)
    BINS["F"] = build("F"); BINS["N"] = build("N", os.path.abspath("ci/narrow.patch"))
    bins = BINS["F"] and BINS["N"]
    th.join(); save()
    if not (bins and ready.get("m") and ok):
        st["void"].append("no binary, model or text"); save(); summarize(h); return 3
    model = os.path.join(mdir, os.path.basename(MFILES[0][0]))
    base = os.path.join(W, "kld_base.bin")
    b = ppl(bins, model, wiki, base, "BASE", "C", 1024, False)
    if b["rc"] or not os.path.exists(base):
        st["void"].append("ppl BASE failed rc %s" % b["rc"])
    else:
        for name, arm, ub in (("N1024", "N", 1024), ("C1", "C", 1), ("UK1", "UK", 1), ("N1", "N", 1),
                              ("C2", "C", 2), ("N2", "N", 2), ("C8", "C", 8), ("N8", "N", 8)):
            ppl(bins, model, wiki, base, name, arm, ub, True)
        os.remove(base)
    orders = [("C", "F", "N", "UK"), ("F", "N", "UK", "C"), ("N", "UK", "C", "F"), ("UK", "C", "F", "N")]
    for rnd, order in enumerate(orders, 1):
        for arm in order:
            bench(bins, model, "%s_r%d" % (arm, rnd), arm, rnd)
    bench(bins, model, "C_aa1", "C", "aa"); bench(bins, model, "C_aa2", "C", "aa")
    st["elapsed_min"] = round((time.time() - T0) / 60, 1); save(); summarize(h)
    return 0


if __name__ == "__main__":
    sys.exit(main())
