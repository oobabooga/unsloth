#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""gw.py (AMD CI gfx1151 Windows GPU job): one run, two parts, stdlib only, no token.

Bins (built in this run, GPU masked) from one tree (gw/src.tar.gz): HIP gfx1151 (TheRock nightly) and Vulkan (SDK 1.4.357.0, KHR
coopmat) with r12 round 94 "94-vk-direct512" applied (opt-in GGML_VK_FA_DIRECT_512=1).

Order (correctness work overlaps the model downloads; every timed phase runs after they finish):
  B1  Vulkan test-backend-ops FLASH_ATTN_EXT, round 94's two -p filters, switch unset / 0 / 1 (fresh process each) + a
      GGML_VK_PIPELINE_STATS=direct512 diagnostic run. Pass = every arm all-pass, no "not supported" on the focused filter,
      engagement marker present with 1 and absent unset / 0.
  A1  HIP test-backend-ops -o MUL_MAT / MUL_MAT_ID -b ROCm0, GGML_HIP_MMQ_PREBIAS 0 and 1 (pass counts, FAIL lines).
  A2  HIP test-mmq-amd, GGML_HIP_MMQ_PREBIAS 0, 1, 0, 1 (TEST_MMQ_AMD_PEAK=59.4, REPS 20), each output saved.
  B2  Gemma-4-26B-A4B UD-Q4_K_XL llama-perplexity on the in-domain Gemma answers corpus (sha256 checked), -c 2048 --chunks 10:
      base logits off/ub512, then KLD for off/ub512 (A/A), off/ub256 (resplit control), on/ub512. Greedy identity off vs on.
  B3  Studio argv replay (f3-w2 plan.json U_r10v / STUDIO.json g26 stvk; only the executable and the switch change), arms
      0/1/1/0 per round, rounds 0..R-1 (prompt seeds of that run), then a 0/0 noise pair; fresh server per arm, warm-up first.
  B4  Negative control: Qwen4-35B-A3B UD-Q4_K_XL Studio Vulkan argv (f3-w1), short prompts (d0, chat), one round 0/1.
  C   llama-bench HIP vs Vulkan (switch unset) on Gemma and Qwen4, -ub 512 -p 512,8192 -d 0,16384 -n 0; Gemma Vulkan also with
      the switch on and an unset A/A repeat; q8_0 KV with the switch on (marker must stay absent).

  python -u gw.py --work W --hip DIR --vk DIR [--rounds 3] [--budget-min 100]
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, statistics as stt, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ["QB_NDEC"] = "192"  # f3-w2's decode length (read by qbench at import)
import f3amd as F  # noqa: E402
import h8bench as H  # noqa: E402

EXE = ".exe"
SW = "GGML_VK_FA_DIRECT_512"; PB = "GGML_HIP_MMQ_PREBIAS"
MARK = "selected direct512 CM1 prefill"
ROCM_VER = "10.3.0a20261107"
CORPUS_SHA = "f698f20a8171e9daecfcc40938868f2abf35f0ce06661167ef5a7ea9faf74724"
FA_FILTERS = [("focus", r"hsk=512,hsv=512,nh=2,nr23=\[8,1\],kv=1024,nb=(75|1024),"), ("hsk512", "hsk=512,hsv=512")]
G, GR = F.G, F.GR; Q4, NEW = F.Q4, F.NEW
GEMMA = (G, GR, "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"); GMTP = (G, GR, "mtp-gemma-4-26B-A4B-it.gguf")
QW1 = (Q4, NEW, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"); QW2 = (Q4, NEW, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf")
# outputs/h2h_fleet5_amd/ci_w2/f3-w2/plan.json:335-390 (= STUDIO.json:93-141 g26 stvk), model / draft paths substituted
G_ARGV = ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "262144", "--video-fps", "1", "--video-timestamp-interval", "2000",
          "-ngl", "-1", "--fit", "off", "--metrics", "--kv-unified", "--threads", "2", "--jinja", "--verbosity", "4", "--model-draft", "@MTP@",
          "--spec-draft-device", "Vulkan0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--reasoning", "on", "--chat-template-kwargs",
          "{\"preserve_thinking\": false}", "--ctx-checkpoints", "8", "--device", "Vulkan0", "--load-mode", "none"]
# outputs/h2h_fleet5_amd/ci_w1/f3-w1 plan.json q4q4 U_r10v (Studio's Vulkan launch for Qwen4 UD-Q4_K_XL)
Q_ARGV = ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "1048576", "--video-fps", "1", "--video-timestamp-interval", "2000",
          "-ngl", "-1", "--fit", "off", "--metrics", "--kv-unified", "--threads", "2", "--jinja", "--verbosity", "4", "--spec-type", "draft-mtp",
          "--spec-draft-n-max", "3", "--spec-draft-sampling", "probabilistic", "--reasoning", "on", "--chat-template-kwargs",
          "{\"preserve_thinking\": true}", "--ctx-checkpoints", "25", "--device", "Vulkan0"]
T0 = time.time()
log = F.log
ST = {"notes": [], "verdict": {}}


def left(b):
    return b * 60 - (time.time() - T0)


def save(O):
    ST["wall_s"] = round(time.time() - T0)
    json.dump(ST, open(os.path.join(O, "gw_status.json"), "w", encoding="utf-8"), indent=1)


def env_with(dirs, extra=None, drop=()):
    e = dict(os.environ)
    for k in (SW, PB) + tuple(drop):
        e.pop(k, None)
    e["PATH"] = os.pathsep.join([d for d in dirs if d] + [e.get("PATH", "")])
    for k, v in (extra or {}).items():
        if v is not None:
            e[k] = str(v)
    return e


def run(cmd, logp, env, timeout):
    t = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, encoding="utf-8", errors="replace")
        rc, out, err = r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = "timeout", (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), ""
    open(logp, "w", encoding="utf-8").write("$ %s\n%s\n--- stderr ---\n%s" % (" ".join(cmd), out, err))
    return rc, out, err, round(time.time() - t, 1)


def tbo_parse(txt):
    m = re.findall(r"(\d+)/(\d+) tests passed", txt)
    fails = [ln.strip()[:300] for ln in txt.splitlines() if "FAIL" in ln and "tests passed" not in ln]
    return {"passed": int(m[-1][0]) if m else None, "total": int(m[-1][1]) if m else None, "fail_lines": len(fails), "fails": fails[:40],
            "not_supported": len(re.findall(r"not supported", txt)), "marker": txt.count(MARK),
            "backend_ok": bool(re.search(r"Backend \S+: .*OK", txt))}


# ---------------- setup
def fetch_models(W):
    F.load_shas()
    jobs = []
    for repo, rev, path in (GEMMA, GMTP, QW1, QW2):
        sha = F.SHAS["%s@%s/%s" % (repo, rev, path)][0]
        sub = "g26" if repo == G else "q4q4"
        jobs.append((F.hf(repo, rev, path), os.path.join(W, "m", sub, os.path.basename(path)), sha))
    return jobs


def rocm_rt(W, O):
    R = os.path.join(W, "rocm_rt"); tgz = os.path.join(W, "rocm_rt.tar.gz")
    if os.path.isdir(os.path.join(R, "bin")):
        return os.path.join(R, "bin")
    os.makedirs(R, exist_ok=True)
    url = "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-%s.tar.gz" % ROCM_VER
    r1 = subprocess.run(["curl.exe", "-fL", "--retry", "5", "-s", "-S", "-o", tgz, url], capture_output=True, text=True, timeout=3600)
    r2 = subprocess.run(["tar.exe", "-xzf", tgz, "-C", R, "--strip-components=1"], capture_output=True, text=True, timeout=3600)
    try:
        os.remove(tgz)
    except Exception:
        pass
    b = os.path.join(R, "bin")
    dll = sorted(os.path.basename(x) for x in glob.glob(os.path.join(b, "amdhip64*.dll")))
    open(os.path.join(O, "rocm_rt.txt"), "w", encoding="utf-8").write("TheRock %s curl rc %s tar rc %s %s\nbin %s\n%s\n" % (
        ROCM_VER, r1.returncode, r2.returncode, r1.stderr[-500:] + r2.stderr[-500:], b, dll))
    return "TheRock %s rt: %s" % (ROCM_VER, dll)


def list_devices(name, d, extra, O):
    rc, out, err, _ = run([os.path.join(d, "llama-server" + EXE), "--list-devices"], os.path.join(O, "devices_%s.txt" % name), env_with([d] + extra), 300)
    rc2, out2, err2, _ = run([os.path.join(d, "llama-server" + EXE), "--version"], os.path.join(O, "version_%s.txt" % name), env_with([d] + extra), 120)
    txt = out + err
    log("devices", name, rc, txt[-600:].replace("\n", " | "))
    return txt


# ---------------- B1 / A1 / A2
def b1(O, vk):
    D = os.path.join(O, "b1_fa"); os.makedirs(D, exist_ok=True); res = {}
    tb = os.path.join(vk, "test-backend-ops" + EXE)
    for sw in (None, "0", "1"):
        for tag, filt in FA_FILTERS:
            k = "%s_sw%s" % (tag, sw if sw is not None else "unset")
            rc, out, err, s = run([tb, "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT", "-p", filt], os.path.join(D, k + ".log"),
                                  env_with([vk], {SW: sw}), 1800)
            res[k] = dict(tbo_parse(out + err), rc=rc, s=s); log("B1", k, json.dumps({x: res[k][x] for x in res[k] if x != "fails"}))
    rc, out, err, s = run([tb, "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT", "-p", FA_FILTERS[0][1]], os.path.join(D, "diag_pipeline_stats_sw1.log"),
                          env_with([vk], {SW: "1", "GGML_VK_PIPELINE_STATS": "direct512"}), 1800)
    txt = out + err
    res["diag_pipeline_stats_sw1"] = {"rc": rc, "marker": txt.count(MARK), "direct512_lines": [ln[:300] for ln in txt.splitlines() if "direct512" in ln][:20]}
    ok = all(res[k]["rc"] == 0 and res[k]["total"] and res[k]["passed"] == res[k]["total"] and res[k]["fail_lines"] == 0
             for k in res if k.startswith(("focus", "hsk512")))
    skip_ok = all(res["focus_sw%s" % s]["not_supported"] == 0 for s in ("unset", "0", "1"))
    ns = {s: res["hsk512_sw%s" % s]["not_supported"] for s in ("unset", "0", "1")}
    mark_ok = res["focus_sw1"]["marker"] >= 1 and res["focus_swunset"]["marker"] == 0 and res["focus_sw0"]["marker"] == 0
    ST["verdict"]["B1"] = {"all_pass": ok, "focus_no_skips": skip_ok, "hsk512_not_supported_by_arm": ns, "marker_on_only": mark_ok,
                           "PASS": bool(ok and skip_ok and mark_ok and len(set(ns.values())) == 1)}
    return res


def a1(O, hip, rt):
    D = os.path.join(O, "a1_tbo"); os.makedirs(D, exist_ok=True); res = {}
    tb = os.path.join(hip, "test-backend-ops" + EXE)
    for e in ("0", "1"):
        for op in ("MUL_MAT", "MUL_MAT_ID"):
            k = "%s_pb%s" % (op, e)
            rc, out, err, s = run([tb, "test", "-o", op, "-b", "ROCm0"], os.path.join(D, "tbo_%s.log" % k), env_with([hip, rt], {PB: e}), 2400)
            res[k] = dict(tbo_parse(out + err), rc=rc, s=s); log("A1", k, json.dumps({x: res[k][x] for x in res[k] if x != "fails"}))
    ST["verdict"]["A1"] = {k: "%s/%s FAIL lines %s rc %s" % (v["passed"], v["total"], v["fail_lines"], v["rc"]) for k, v in res.items()}
    ST["verdict"]["A1"]["PASS"] = all(v["rc"] == 0 and v["total"] and v["passed"] == v["total"] for v in res.values())
    return res


def mmq_parse(txt):
    out = {}
    for ln in txt.splitlines():
        t = ln.split()
        if len(t) >= 4 and t[0] == "case" and "md5" in t and "us" in t:
            kv = {t[i]: t[i + 1] for i in range(2, len(t) - 1, 2)}
            try:
                out[t[1]] = {"md5": kv.get("md5"), "us": float(kv["us"]), "min_us": float(kv.get("min", "nan")), "tops": float(kv.get("tops", "nan")),
                             "pct": float(kv["pct"]) if "pct" in kv else None, "gbs": float(kv["gbs"]) if "gbs" in kv else None, "repeat": kv.get("repeat")}
            except (KeyError, ValueError):
                pass
    return out


def a2(O, hip, rt):
    D = os.path.join(O, "a2_mmq"); os.makedirs(D, exist_ok=True); res = {}
    for tag, e in (("pb0", "0"), ("pb1", "1"), ("pb0_aa", "0"), ("pb1_aa", "1")):
        rc, out, err, s = run([os.path.join(hip, "test-mmq-amd" + EXE)], os.path.join(D, "mmq_%s.txt" % tag),
                              env_with([hip, rt], {PB: e, "TEST_MMQ_AMD_PEAK": "59.4", "TEST_MMQ_AMD_REPS": "20"}), 1800)
        res[tag] = {"rc": rc, "s": s, "cases": mmq_parse(out)}; log("A2", tag, "rc", rc, len(res[tag]["cases"]), "cases in", s, "s")
    c0 = res["pb0"]["cases"]; rows = []
    for name in c0:
        g = lambda t, f: res[t]["cases"].get(name, {}).get(f)  # noqa: E731
        u0 = [x for x in (g("pb0", "us"), g("pb0_aa", "us")) if x]; u1 = [x for x in (g("pb1", "us"), g("pb1_aa", "us")) if x]
        rows.append({"case": name, "us_pb0": u0, "us_pb1": u1, "pct_pb1": g("pb1", "pct"),
                     "aa_spread_pct": round(100 * abs(u0[0] - u0[1]) / u0[0], 2) if len(u0) == 2 else None,
                     "pb1_vs_pb0_pct": round(100 * (stt.mean(u0) / stt.mean(u1) - 1), 2) if u0 and u1 else None,
                     "md5_same": len({g(t, "md5") for t in ("pb0", "pb1", "pb0_aa", "pb1_aa")}) == 1})
    ST["A2_rows"] = rows
    ST["verdict"]["A2"] = {"cases": len(rows), "md5_identical_all_arms": sum(r["md5_same"] for r in rows),
                           "median_pb1_vs_pb0_pct": stt.median([r["pb1_vs_pb0_pct"] for r in rows if r["pb1_vs_pb0_pct"] is not None] or [0]),
                           "median_aa_spread_pct": stt.median([r["aa_spread_pct"] for r in rows if r["aa_spread_pct"] is not None] or [0])}
    return res


# ---------------- B2
def ppl_parse(txt):
    g = lambda p: (re.findall(p, txt) or [None])[-1]  # noqa: E731
    return {"ppl": g(r"Mean PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "ppl_base": g(r"Mean PPL\(base\)\s*:\s*([\d.]+)"),
            "mean_kld": g(r"Mean\s+KLD:\s+([-\d.]+)"), "p99_kld": g(r"99\.0%\s+KLD:\s+([-\d.]+)"), "max_kld": g(r"Maximum KLD:\s+([-\d.]+)"),
            "same_top": g(r"Same top p:\s+([\d.]+)"), "chunks": g(r"calculating (?:perplexity|KL divergence) over (\d+) chunks") or g(r"over (\d+) chunks"),
            "marker": txt.count(MARK), "nan": bool(re.search(r"\bnan\b|\binf\b", txt, re.I))}


def b2(O, vk, M, corpus):
    D = os.path.join(O, "b2_kld"); os.makedirs(D, exist_ok=True); res = {}
    base = os.path.join(D, "..", "..", "kld_base_g26.bin")
    common = [os.path.join(vk, "llama-perplexity" + EXE), "-m", M, "-ngl", "99", "-fa", "on", "-b", "2048", "-c", "2048", "--chunks", "10", "-f", corpus]
    for k, sw, ub, kl in (("base_off_ub512", "0", 512, False), ("off_ub512_aa", "0", 512, True), ("off_ub256", "0", 256, True), ("on_ub512", "1", 512, True)):
        args = common + ["-ub", str(ub), "--kl-divergence-base", base] + (["--kl-divergence"] if kl else [])
        rc, out, err, s = run(args, os.path.join(D, k + ".log"), env_with([vk], {SW: sw}), 1800)
        res[k] = dict(ppl_parse(out + err), rc=rc, s=s); log("B2", k, json.dumps(res[k]))
        if k == "base_off_ub512" and rc != 0:
            ST["notes"].append("KLD base failed rc %s" % rc); break
    try:
        os.remove(base)
    except Exception:
        pass
    f = lambda k, x: float(res.get(k, {}).get(x) or "nan")  # noqa: E731
    on, ctl = "on_ub512", "off_ub256"
    b = f("base_off_ub512", "ppl")
    v = {"finite": all(res.get(k, {}).get("rc") == 0 and not res[k]["nan"] for k in res),
         "on_marker": res.get(on, {}).get("marker", 0), "off_markers": sum(res[k]["marker"] for k in res if k != on),
         "mean_kld_on_le_ctl": f(on, "mean_kld") <= f(ctl, "mean_kld"), "p99_kld_on_le_ctl": f(on, "p99_kld") <= f(ctl, "p99_kld"),
         "same_top_on_ge_ctl": f(on, "same_top") >= f(ctl, "same_top"),
         "ppl_drift_on_pct": round(100 * (f(on, "ppl") / b - 1), 3) if b == b else None,
         "ppl_drift_ctl_pct": round(100 * (f(ctl, "ppl") / b - 1), 3) if b == b else None}
    v["ppl_drift_on_le_ctl"] = v["ppl_drift_on_pct"] is not None and abs(v["ppl_drift_on_pct"]) <= abs(v["ppl_drift_ctl_pct"])
    v["PASS"] = bool(v["finite"] and v["on_marker"] >= 1 and v["off_markers"] == 0 and v["mean_kld_on_le_ctl"] and v["p99_kld_on_le_ctl"]
                     and v["same_top_on_ge_ctl"] and v["ppl_drift_on_le_ctl"])
    ST["verdict"]["B2_kld"] = v
    return res


def post(port, path, body, timeout=1800):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def greedy(O, vk, M, corpus_txt):
    D = os.path.join(O, "b2_greedy"); os.makedirs(D, exist_ok=True)
    prompts = {"long_a": corpus_txt[:12000], "long_b": corpus_txt[30000:42000],
               "short": "Explain in detail how a hash map resolves collisions, with an example in Python."}
    out = {}
    for arm, sw in (("off", "0"), ("on", "1")):
        lp = os.path.join(D, "srv_%s.log" % arm); lf = open(lp, "w", encoding="utf-8", errors="replace")
        cmd = [os.path.join(vk, "llama-server" + EXE), "-m", M, "--host", "127.0.0.1", "--port", str(F.PORT), "-ngl", "99", "-fa", "on",
               "-c", "8192", "-b", "2048", "-ub", "512", "-np", "1"]
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env_with([vk], {SW: sw}), creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        t = time.time(); ok = False
        while time.time() - t < 900 and p.poll() is None:
            if H.qbench.health(F.PORT, "/health"):
                ok = True; break
            time.sleep(1)
        out[arm] = {}
        for k, pr in prompts.items():
            if not ok:
                break
            try:
                r = post(F.PORT, "/completion", {"prompt": pr, "n_predict": 128, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False,
                                                 "return_tokens": True})
                out[arm][k] = {"tokens": r.get("tokens") or [], "text_sha": hashlib.sha1((r.get("content") or "").encode()).hexdigest()[:10],
                               "n_prompt": (r.get("timings") or {}).get("prompt_n"), "pp": (r.get("timings") or {}).get("prompt_per_second")}
            except Exception as e:
                out[arm][k] = {"err": str(e)[:200]}
        H.kill_tree(p); lf.close(); time.sleep(3)
        out[arm]["_marker"] = open(lp, encoding="utf-8", errors="replace").read().count(MARK)
    rows = {}
    for k in prompts:
        a, b = out.get("off", {}).get(k, {}).get("tokens"), out.get("on", {}).get(k, {}).get("tokens")
        if a is None or b is None:
            rows[k] = {"status": "missing"}; continue
        fd = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if fd is None and len(a) != len(b):
            fd = min(len(a), len(b))
        rows[k] = {"identical": fd is None, "first_diff": fd, "n": [len(a), len(b)], "n_prompt": out["off"][k].get("n_prompt"),
                   "tok_off": a[fd] if fd is not None and fd < len(a) else None, "tok_on": b[fd] if fd is not None and fd < len(b) else None,
                   "sha": [out["off"][k].get("text_sha"), out["on"][k].get("text_sha")]}
    rows["_markers"] = {"off": out.get("off", {}).get("_marker"), "on": out.get("on", {}).get("_marker")}
    json.dump(out, open(os.path.join(D, "greedy_raw.json"), "w", encoding="utf-8"))
    ST["verdict"]["B2_greedy"] = rows
    log("B2 greedy", json.dumps(rows))
    return rows


# ---------------- B3 / B4
def arm(name, vk, model, argv, files, sw):
    return {"name": name, "cmd": [os.path.join(vk, "llama-server" + EXE), "-m", model, "--host", "127.0.0.1", "--port", str(F.PORT)] + list(argv),
            "port": F.PORT, "ready_s": 1500, "extra_body": F.EX, "files": files,
            "env": {"PATH": os.pathsep.join([vk, os.environ.get("PATH", "")]), SW: sw}}


def run_seq(O, group, seq, scens):
    """seq: [(round index, arm)] launched in this exact order (h8bench.launch: page-cache pre-read, idle wait, warm-up, scenarios)."""
    od = os.path.join(O, "bench", group); os.makedirs(od, exist_ok=True)
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    rf = open(os.path.join(od, "rows.jsonl"), "a", encoding="utf-8"); t = time.time()
    for rnd, a in seq:
        log("launch", group, "round", rnd, a["name"], SW, "=", a["env"][SW])
        H.launch(a, od, rnd, P, scens, rf, "none", 10 ** 9)
    rf.close()
    return (time.time() - t) / max(1, len(seq))


def summarize_group(O, group):
    od = os.path.join(O, "bench", group); rows = [json.loads(x) for x in open(os.path.join(od, "rows.jsonl"), encoding="utf-8")]
    marks = {}
    for f in glob.glob(os.path.join(od, "srv_*.log")):
        marks[os.path.basename(f)] = open(f, encoding="utf-8", errors="replace").read().count(MARK)
    by = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        fam = r["arm"].split("_")[0]  # off / on
        k = (fam, r["scen"], r.get("turn", 0))
        by.setdefault(k, []).append(r)
    tab = {}
    for (fam, sc, tu), rs in sorted(by.items()):
        med = lambda f: (round(stt.median([x[f] for x in rs if x.get(f) is not None]), 3) if any(x.get(f) is not None for x in rs) else None)  # noqa: E731
        acc = [x["draft_acc"] / x["draft_n"] for x in rs if x.get("draft_n")]
        tab["%s / %s / t%d" % (fam, sc, tu)] = {"n": len(rs), "srv_pp": med("srv_pp"), "pp": med("pp"), "ttft": med("ttft"), "dec": med("dec"),
                                            "srv_dec": med("srv_dec"), "wall": med("wall"), "acc": round(stt.median(acc), 4) if acc else None,
                                            "shas": sorted({x.get("sha") for x in rs})}
    bad = [r for r in rows if r.get("status") not in ("ok", "peak")]
    on_l = {k: v for k, v in marks.items() if "_on_" in k}; off_l = {k: v for k, v in marks.items() if "_off_" in k}
    return {"table": tab, "bad_rows": len(bad), "bad": bad[:10], "markers_on": on_l, "markers_off": off_l,
            "engaged_all_on": bool(on_l) and all(v >= 1 for v in on_l.values()), "off_clean": all(v == 0 for v in off_l.values())}


def aa_split(O, group, names_a, names_b, scen, field="srv_pp"):
    rows = [json.loads(x) for x in open(os.path.join(O, "bench", group, "rows.jsonl"), encoding="utf-8")]
    g = lambda ns: [r[field] for r in rows if r.get("status") == "ok" and r["arm"] in ns and r["scen"] == scen and r.get("turn", 0) == 0 and r.get(field)]  # noqa: E731
    a, b = g(names_a), g(names_b)
    return round(100 * (stt.median(b) / stt.median(a) - 1), 2) if a and b else None


# ---------------- C
def bench(O, tag, d, extra_dirs, model, sw, kv="f16", pd=("512,8192", "0,16384"), reps=3, verbose=False):
    D = os.path.join(O, "c_bench"); os.makedirs(D, exist_ok=True)
    cmd = [os.path.join(d, "llama-bench" + EXE), "-m", model, "-ngl", "99", "-fa", "1", "-ctk", kv, "-ctv", kv, "-b", "2048", "-ub", "512",
           "-p", pd[0], "-d", pd[1], "-n", "0", "-r", str(reps), "-o", "json"] + (["-v"] if verbose else [])
    rc, out, err, s = run(cmd, os.path.join(D, tag + ".log"), env_with([d] + extra_dirs, {SW: sw}), 2400)
    cells = {}
    try:
        for e in json.loads(out[out.index("["):]):
            cells["pp%d@d%d" % (e["n_prompt"], e["n_depth"])] = [round(e["avg_ts"], 1), round(e.get("stddev_ts", 0), 1)]
    except Exception as e:
        cells["_parse_error"] = str(e)[:200]
    r = {"rc": rc, "s": s, "cells": cells, "marker": (out + err).count(MARK), "sw": sw}
    log("C", tag, json.dumps(r)); return r



def write_summary(O):
    L = ["# gemm-w: AMD MMQ pre-bias (HIP) + r12 r94 94-vk-direct512 (Vulkan), Windows gfx1151", "",
         "wall %s s; notes: %s" % (ST.get("wall_s"), "; ".join(ST["notes"]) or "none"), ""]
    L += ["## Verdicts", "```", json.dumps(ST["verdict"], indent=1)[:12000], "```", ""]
    if ST.get("A2_rows"):
        L += ["## A2 test-mmq-amd (us per product; PREBIAS 0 runs, 1 runs; pb1 vs pb0 speedup %; A/A spread % of pb0)", "",
              "| case | pb0 us | pb1 us | pb1 % peak | pb1 vs pb0 % | A/A % | md5 same |", "|---|---|---|---|---|---|---|"]
        for r in ST["A2_rows"]:
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (r["case"], r["us_pb0"], r["us_pb1"], r["pct_pb1"], r["pb1_vs_pb0_pct"], r["aa_spread_pct"], r["md5_same"]))
        L.append("")
    for g in ("g26", "q4ctl"):
        s = ST.get("B3", {}).get(g) if g == "g26" else ST.get("B4")
        if not s:
            continue
        L += ["## %s Studio replay (median: server prompt t/s, client TTFT s, client decode t/s, server decode t/s, draft acceptance, wall s)" % g, "",
              "| arm/scen/turn | n | srv_pp | ttft | dec | srv_dec | acc | wall | text shas |", "|---|---|---|---|---|---|---|---|---|"]
        for k, v in s["table"].items():
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (k, v["n"], v["srv_pp"], v["ttft"], v["dec"], v["srv_dec"], v["acc"], v["wall"], " ".join(map(str, v["shas"]))))
        L += ["", "markers on: %s; off clean: %s; bad rows %s; A/A and on/off deltas: %s" % (s["engaged_all_on"], s["off_clean"], s["bad_rows"],
                                                                                              json.dumps(s.get("deltas"))), ""]
    if ST.get("C"):
        L += ["## C llama-bench (t/s, [avg, stddev]); -ub 512 -fa 1 f16 KV", "", "| run | switch | marker | " + " | ".join(
            ["pp512@d0", "pp8192@d0", "pp512@d16384", "pp8192@d16384"]) + " |", "|---|---|---|---|---|---|---|"]
        for k, v in ST["C"].items():
            L.append("| %s | %s | %s | %s |" % (k, v["sw"], v["marker"], " | ".join(str(v["cells"].get(c)) for c in ("pp512@d0", "pp8192@d0", "pp512@d16384", "pp8192@d16384"))))
        L.append("")
    open(os.path.join(O, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--hip", required=True); ap.add_argument("--vk", required=True)
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--budget-min", type=float, default=100)
    ap.add_argument("--phases", default="A,B,C", help="comma list of A (HIP MMQ), B (Vulkan direct512 rider), C (HIP vs Vulkan llama-bench)")
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); B = a.budget_min
    hip, vk = a.hip, a.vk
    PH = set(a.phases.split(","))
    have_hip = os.path.exists(os.path.join(hip, "test-mmq-amd" + EXE)); have_vk = os.path.exists(os.path.join(vk, "llama-server" + EXE))
    ST["bins"] = {"hip": have_hip, "vk": have_vk}
    corpus = os.path.join(HERE, "gemma_answers.txt")
    csha = hashlib.sha256(open(corpus, "rb").read()).hexdigest(); ST["corpus_sha_ok"] = csha == CORPUS_SHA
    if not ST["corpus_sha_ok"]:
        ST["notes"].append("HARNESS VOID: corpus sha %s" % csha)
    ex = cf.ThreadPoolExecutor(6)
    fut_m = [ex.submit(F.fetch, *j) for j in fetch_models(W)]
    fut_rt = ex.submit(rocm_rt, W, O) if have_hip else None
    save(O)
    # B1 (Vulkan correctness) while the models download
    if have_vk and "B" in PH:
        ST["devices_vk"] = list_devices("vk", vk, [], O)[-1500:]
        try:
            ST["B1"] = b1(O, vk)
        except Exception as e:
            ST["notes"].append("B1 failed: %r" % e); log("B1 failed", e)
        save(O)
    else:
        ST["notes"].append("Vulkan build artifact missing")
    rt = None
    if fut_rt:
        try:
            log(fut_rt.result()); rt = os.path.join(W, "rocm_rt", "bin")
        except Exception as e:
            ST["notes"].append("ROCm runtime failed: %r" % e)
    if have_hip and rt and "A" in PH:
        ST["devices_hip"] = list_devices("hip", hip, [rt], O)[-1500:]
        try:
            ST["A1"] = a1(O, hip, rt)
        except Exception as e:
            ST["notes"].append("A1 failed: %r" % e); log("A1 failed", e)
        save(O)
    elif not have_hip:
        ST["notes"].append("HIP build artifact missing")
    for f in fut_m:
        try:
            log(f.result())
        except Exception as e:
            ST["notes"].append("fetch failed: %s" % e); log("FETCH FAILED", e)
    log("downloads done at %.0f s" % (time.time() - T0)); ST["downloads_done_s"] = round(time.time() - T0); save(O)
    if have_hip and rt and "A" in PH:  # timing after the downloads finished (quiet host)
        try:
            ST["A2"] = a2(O, hip, rt)
        except Exception as e:
            ST["notes"].append("A2 failed: %r" % e); log("A2 failed", e)
        save(O)
    gm = os.path.join(W, "m", "g26", os.path.basename(GEMMA[2])); gmtp = os.path.join(W, "m", "g26", os.path.basename(GMTP[2]))
    qm = os.path.join(W, "m", "q4q4", os.path.basename(QW1[2])); qm2 = os.path.join(W, "m", "q4q4", os.path.basename(QW2[2]))
    have_g = os.path.exists(gm + ".ok") and os.path.exists(gmtp + ".ok"); have_q = os.path.exists(qm + ".ok") and os.path.exists(qm2 + ".ok")
    if have_vk and have_g and "B" in PH:
        try:
            ST["B2"] = b2(O, vk, gm, corpus); save(O)
            ST["B2_greedy"] = greedy(O, vk, gm, open(corpus, encoding="utf-8", errors="replace").read())
        except Exception as e:
            ST["notes"].append("B2 failed: %r" % e); log("B2 failed", e)
        save(O)
        # B3 Studio replay: 0/1/1/0 per round; reserve ~22 min for B4 + C
        try:
            av = [x if x != "@MTP@" else gmtp for x in G_ARGV]; files = [gm, gmtp]
            mk = lambda n, sw: arm(n, vk, gm, av, files, sw)  # noqa: E731
            scens = ["pp8k", "d0", "d16k", "chat"]; R = a.rounds; per = None; done = 0
            for r in range(R):
                need = (per or 90.0) * 4 + (per or 90.0) * 2 + 22 * 60
                if r > 0 and left(B) < need:
                    ST["notes"].append("B3 rounds cut %d -> %d (budget)" % (R, r)); break
                p = run_seq(O, "g26", [(r, mk("off_a", "0")), (r, mk("on_a", "1")), (r, mk("on_b", "1")), (r, mk("off_b", "0"))], scens)
                per = p if per is None else (per + p) / 2; done += 1; log("B3 round", r, "per launch %.0f s" % p)
            run_seq(O, "g26", [(0, mk("off_n1", "0")), (0, mk("off_n2", "0"))], scens)  # 0/0 noise control
            s = summarize_group(O, "g26")
            s["rounds_done"] = done
            s["deltas"] = {sc: {"on_vs_off_srv_pp_pct": aa_split(O, "g26", ["off_a", "off_b"], ["on_a", "on_b"], sc),
                                "aa_offa_vs_offb_pct": aa_split(O, "g26", ["off_a"], ["off_b"], sc),
                                "aa_noise_pair_pct": aa_split(O, "g26", ["off_n1"], ["off_n2"], sc),
                                "on_vs_off_srv_dec_pct": aa_split(O, "g26", ["off_a", "off_b"], ["on_a", "on_b"], sc, "srv_dec"),
                                "on_vs_off_ttft_pct": aa_split(O, "g26", ["off_a", "off_b"], ["on_a", "on_b"], sc, "ttft")} for sc in scens}
            ST.setdefault("B3", {})["g26"] = s
            d16 = s["deltas"]["d16k"]; noise = max(abs(d16["aa_offa_vs_offb_pct"] or 0), abs(d16["aa_noise_pair_pct"] or 0))
            ST["verdict"]["B3"] = {"engaged_all_on": s["engaged_all_on"], "off_clean": s["off_clean"], "bad_rows": s["bad_rows"],
                                   "d16k_prefill_gain_pct": d16["on_vs_off_srv_pp_pct"], "d16k_aa_noise_pct": noise,
                                   "d16k_gain_ge4_above_noise": (d16["on_vs_off_srv_pp_pct"] or -99) >= 4 + noise,
                                   "decode_flat_d0_pct": s["deltas"]["d0"]["on_vs_off_srv_dec_pct"]}
        except Exception as e:
            ST["notes"].append("B3 failed: %r" % e); log("B3 failed", e)
        save(O)
    if have_vk and have_q and "B" in PH:
        try:
            files = [qm, qm2]
            run_seq(O, "q4ctl", [(0, arm("off_a", vk, qm, Q_ARGV, files, "0")), (0, arm("on_a", vk, qm, Q_ARGV, files, "1"))], ["d0", "chat"])
            s = summarize_group(O, "q4ctl")
            s["deltas"] = {sc: {"on_vs_off_srv_pp_pct": aa_split(O, "q4ctl", ["off_a"], ["on_a"], sc),
                                "on_vs_off_srv_dec_pct": aa_split(O, "q4ctl", ["off_a"], ["on_a"], sc, "srv_dec")} for sc in ("d0", "chat")}
            ST["B4"] = s; ST["verdict"]["B4_qwen4_ctl"] = {"marker_absent_on": not any(s["markers_on"].values()), "deltas": s["deltas"]}
        except Exception as e:
            ST["notes"].append("B4 failed: %r" % e); log("B4 failed", e)
        save(O)
    # C: HIP vs Vulkan prompt speed at depth (+ switch on, A/A, q8_0 KV control)
    C = ST.setdefault("C", {})
    reps = 3 if left(B) > 22 * 60 else 2
    if reps < 3:
        ST["notes"].append("C reps cut to 2 (budget)")
    try:
        if have_g and have_vk:
            C["g26_vk_unset"] = bench(O, "g26_vk_unset", vk, [], gm, None, reps=reps, verbose=True)
        if have_g and have_hip and rt:
            C["g26_hip"] = bench(O, "g26_hip", hip, [rt], gm, None, reps=reps)
        if have_g and have_vk:
            C["g26_vk_sw1"] = bench(O, "g26_vk_sw1", vk, [], gm, "1", reps=reps, verbose=True)
        if have_q and have_vk:
            C["q4_vk_unset"] = bench(O, "q4_vk_unset", vk, [], qm, None, reps=reps)
        if have_q and have_hip and rt:
            C["q4_hip"] = bench(O, "q4_hip", hip, [rt], qm, None, reps=reps)
        if have_g and have_vk and "B" in PH and left(B) > 6 * 60:
            C["g26_vk_unset_aa"] = bench(O, "g26_vk_unset_aa", vk, [], gm, None, reps=reps, verbose=True)
        elif have_g:
            ST["notes"].append("C Gemma Vulkan A/A repeat skipped (budget)")
        if have_g and have_vk and "B" in PH and left(B) > 3 * 60:
            r = bench(O, "g26_vk_sw1_q8kv", vk, [], gm, "1", kv="q8_0", pd=("4096", "16384"), reps=1, verbose=True)
            r["note"] = "q8_0 K/V, pp4096 at depth 16384, switch on: the selector requires F16 K/V, so no marker is expected"; C["g26_vk_sw1_q8kv"] = r
            ST["verdict"]["C_q8kv_marker_absent"] = r["marker"] == 0
        else:
            ST["notes"].append("C q8_0 KV control skipped (budget)")
        ST["verdict"]["C_marker"] = {k: v["marker"] for k, v in C.items()}
    except Exception as e:
        ST["notes"].append("C failed: %r" % e); log("C failed", e)
    save(O); write_summary(O)
    log("\n" + open(os.path.join(O, "SUMMARY.md"), encoding="utf-8").read()[:20000])
    print("=== GW DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
