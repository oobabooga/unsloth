#!/usr/bin/env python3
"""ab171.py: o1 r171 verify of g15 r32 32a (Vulkan GGML_VK_MOE_GATE_UP_Q8=1) and 32b (HIP GGML_HIP_HC_MIX2_DOWN_R=4|8) on one AMD
box (AMD CI gfx1151 Linux, or a DEGIMA R9700 / 9060 XT pod with --backends vk). One build per backend serves every arm.

0. Setup (parallel): public r14.2 release source b13171-mix-036ab38 (sha256) + 32a + 32b + o1r171 test cases, built for Vulkan and
   HIP (build171.sh); models at pinned revisions (sha256 = LFS): Qwen4-35B-A3B UD-Q4_K_XL (+ mmproj), gemma-4-26B-A4B-it UD-Q4_K_XL
   (+ its MTP drafter), Inkling-2-Mini UD-Q4_K_XL (+ its DSpark drafter); Studio main cloned; Studio's Auto argv + env captured
   plan-only on THIS host against each built llama-server (studio_argv_real.py, --spec auto --ctx 0).
1. Op tests. vk: test-backend-ops -o MUL_MAT_FUSION (all cases) switch unset and =1, MUL_MAT_ID with =1, MUL_MAT (q4_K) with =1;
   moe_q8_bitid unset vs =1 (FNV hash per case: bit identity of the fused Q8_1 path vs the stock unfused path, Qwen4 and Gemma-4
   expert shapes, 1..9 tokens, with and without the reshape reuse). hip: -o HC_MIX2 with R unset / 4 / 8.
2. Logit check (llama-perplexity, 2 chunks of 512, -ngl 99 -fa on, --kl-divergence-base): per model and ubatch U (vk 1, 4;
   hip 1, 4): arm A twice (A/A determinism), each switch arm once; base files compared byte for byte (identical = same log-probs to
   the file's uint16 precision); a differing arm gets a --kl-divergence run against A's base (mean / 99.9% / max KLD, same top p).
3. Speed under Studio Auto argv, fresh server per run, cache_prompt false, greedy: warm (discarded), then vk ABBA x blocks (A unset,
   B =1) and hip ABCCBA x blocks (A unset, B R=4, C R=8), then an A/A pair. Each run: warmup, pp512 prompt (2 tok), d0 (256 tok
   short-prompt decode, with Studio's own speculative setup). Engagement read from each server log.
Gates in out/ab171.json (README.md). Exit 0 = analysis complete (verdicts inside), 3 = NOT_RUN (setup), 4 = harness error.
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rocprof_pp8k as R  # noqa: E402  (one_run / stop / health / chat / apply_env; imports i24596 as K)

K = R.K
log = R.log
SRC = K.REL + "llama.cpp-source-b13171-mix-036ab38.tar.gz"
SRC_SHA = "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2"
PATCH_SHA = {"32a-vk-moe-gate-up-q8-1.patch": "a2b2046b46c158e2", "32b-hip-hc-mix2-down-unroll.patch": "301bccf7988c936f",
             "o1r171-tbo-cases.patch": "e25da29c04020f38"}
MODELS = {
    "q4": ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
           ["UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "mmproj-F16.gguf"]),
    "g26": ("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841",
            ["gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "mtp-gemma-4-26B-A4B-it.gguf"]),
    "ink": ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1",
            ["Inkling-2-Mini-UD-Q4_K_XL.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf"]),
}
SW = {"vk": "GGML_VK_MOE_GATE_UP_Q8", "hip": "GGML_HIP_HC_MIX2_DOWN_R"}
ARMS = {"vk": {"A": "", "B": "1"}, "hip": {"A": "", "B": "4", "C": "8"}}
ENG = {"vk": re.compile(r"MOE_GATE_UP_Q8 engaged \(#\d+, type=(\S+), K=(\d+), M=(\d+), nei0=(\d+), n_tok=(\d+)\)"),
       "hip": re.compile(r"hc_mix2_down_hip_unroll_f32 engaged \(#\d+, nt=(\d+), R=(\d+), n_rows=(\d+)\)")}
DEV = {"vk": "Vulkan0", "hip": "ROCm0"}
D0 = ("Write a 300-word story about a lighthouse keeper who finds a message in a bottle.", 256)
KLD_RE = {"mean": r"Mean\s+KLD:\s+([-\d.eE+]+)", "p999": r"99\.9%\s+KLD:\s+([-\d.eE+]+)", "max": r"Maximum KLD:\s+([-\d.eE+]+)",
          "same_top_p": r"Same top p:\s+([-\d.eE+]+)", "ppl": r"Mean\s+PPL\(Q\)\s*:\s+([-\d.eE+]+)"}


def sha_ok(path, prefix):
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return h, h.startswith(prefix)


def run(cmd, env, out, timeout):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, encoding="utf-8", errors="replace")
        txt, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as te:
        txt, rc = "TIMEOUT %s\n%s" % (te, (te.stdout or b"")[-4000:] if isinstance(te.stdout, bytes) else (te.stdout or "")), -9
    open(out, "w", encoding="utf-8").write(txt)
    return rc, txt, round(time.time() - t0, 1)


def eng_lines(be, txt):
    return [m.groups() for m in ENG[be].finditer(txt)]


def lib_env(be, st):
    b = st["build"][be]
    e = dict(os.environ)
    e["LD_LIBRARY_PATH"] = os.pathsep.join([x for x in (b["bin"], b.get("lib") or "", os.environ.get("LD_LIBRARY_PATH", "")) if x])
    for k in SW.values():
        e.pop(k, None)
    return e


# ---------------------------------------------------------------- setup
def setup(a, W, O, st, save):
    sh = json.load(open(os.path.join(HERE, "model_sha.json"), encoding="utf-8"))
    for f, p in PATCH_SHA.items():
        h, ok = sha_ok(os.path.join(HERE, f), p)
        st.setdefault("patch_sha256", {})[f] = h
        if not ok:
            st["notes"].append("HARNESS: patch %s sha %s does not start with %s" % (f, h, p)); save(); sys.exit(4)
    tgz = os.path.join(W, "dl", os.path.basename(SRC))
    paths = {}

    def builds():
        log(K.fetch(SRC, tgz, SRC_SHA))
        res = {}
        for be in a.backends:
            env = dict(os.environ); env["GFX"] = a.gfx
            r = subprocess.run(["bash", os.path.join(HERE, "build171.sh"), W, tgz, be], capture_output=True, text=True, timeout=5400,
                               encoding="utf-8", errors="replace", env=env)
            open(os.path.join(O, "build171_%s.stdout.txt" % be), "w", encoding="utf-8").write(r.stdout + r.stderr)
            log("build171", be, "rc", r.returncode, r.stdout[-1200:])
            if r.returncode == 0:
                res[be] = json.load(open(os.path.join(O, "build_%s.json" % be), encoding="utf-8"))
            else:
                st["notes"].append("build %s failed (rc %s): %s" % (be, r.returncode, (r.stdout + r.stderr)[-600:]))
        return res

    t0 = time.time()
    with cf.ThreadPoolExecutor(6) as ex:
        futs = []
        for m in a.models:
            repo, rev, files = MODELS[m]
            md = os.path.join(a.models_dir or os.path.join(W, "m"), m)
            paths[m] = [os.path.join(md, os.path.basename(f)) for f in files]
            for f in files:
                futs.append(ex.submit(K.fetch, "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), os.path.join(md, os.path.basename(f)),
                                      sh["%s@%s/%s" % (repo, rev, f)][0]))
        cap = ex.submit(K.capture_python, W, O)
        bf = ex.submit(builds)
        bad = []
        for f in futs:
            try:
                log(f.result())
            except Exception as e:  # noqa: BLE001
                bad.append(str(e)); log("FETCH FAILED", e)
        cap_py, cap_gpu = cap.result()
        st["build"] = bf.result()
    st["setup_s"] = round(time.time() - t0); st["torch_gpu"] = cap_gpu; st["model_paths"] = paths
    if bad:
        st["notes"].append("NOT RUN: downloads failed: %s" % bad[:3]); save(); sys.exit(3)
    if not st["build"]:
        st["notes"].append("NOT RUN: no backend built"); save(); sys.exit(3)
    for be in list(st["build"]):
        pv = ""
        r = subprocess.run([os.path.join(st["build"][be]["bin"], "llama-server"), "--list-devices"], capture_output=True, text=True,
                           env=lib_env(be, st), timeout=300, encoding="utf-8", errors="replace")
        pv = r.stdout + r.stderr
        open(os.path.join(O, "devices_%s.txt" % be), "w", encoding="utf-8").write(pv)
        if DEV[be] not in pv:
            st["notes"].append("%s build lists no %s: backend dropped" % (be, DEV[be])); st["build"].pop(be)
    if not st["build"]:
        st["notes"].append("NOT RUN: no built backend sees a GPU"); save(); sys.exit(3)
    # Vulkan driver identity
    dv = ""
    for c in (["vulkaninfo", "--summary"], ["sh", "-c", "dpkg-query -W -f '${Package} ${Version}\\n' mesa-vulkan-drivers libvulkan1 2>&1"]):
        try:
            r = subprocess.run(c, capture_output=True, text=True, timeout=120)
            dv += "$ %s (rc %s)\n%s%s\n" % (" ".join(c), r.returncode, r.stdout[-5000:], r.stderr[-800:])
        except Exception as e:  # noqa: BLE001
            dv += "$ %s: %s\n" % (" ".join(c), e)
    open(os.path.join(O, "vk_driver.txt"), "w", encoding="utf-8").write(dv)
    # Studio capture
    src = os.path.join(W, "unsloth")
    if not os.path.isdir(os.path.join(src, "studio")):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=False, timeout=1800)
    st["studio_commit"] = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
    pb = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "backend_probe.py"), os.path.join(src, "studio")], capture_output=True,
                        text=True, timeout=900, encoding="utf-8", errors="replace")
    open(os.path.join(O, "studio_backend_probe.txt"), "w", encoding="utf-8").write(pb.stdout + pb.stderr)
    caps = {}
    for be in st["build"]:
        for m in a.models:
            if be == "hip" and m != "q4":
                continue  # 32b is the Qwen4 hc mix only
            t = "st%s_%s" % (be, m)
            j = os.path.join(O, "sargv", "%s.json" % t); os.makedirs(os.path.dirname(j), exist_ok=True)
            e = lib_env(be, st); e["PYTHONDONTWRITEBYTECODE"] = "1"
            r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                "--fakebin", os.path.join(st["build"][be]["bin"], "llama-server"), "--model", paths[m][0], "--ctx", "0",
                                "--spec", "auto", "--label", t, "--out-json", j], capture_output=True, text=True, env=e, timeout=900,
                               encoding="utf-8", errors="replace")
            open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
            try:
                rj = json.load(open(j, encoding="utf-8"))
                assert r.returncode == 0 and rj.get("argv")
                caps[(be, m)] = {"argv": K.clean(rj["argv"]), "env": rj.get("env_added") or {}, "argv_raw": rj["argv"]}
                if SW[be] in caps[(be, m)]["env"]:
                    st["notes"].append("Studio env sets %s itself for %s/%s (removed per arm)" % (SW[be], be, m))
            except Exception as ex_:  # noqa: BLE001
                st["notes"].append("studio capture %s failed (rc %s): %s" % (t, r.returncode, ex_))
    st["studio"] = {"%s/%s" % k: v for k, v in caps.items()}
    save()
    if not caps:
        st["notes"].append("NOT RUN: no Studio capture"); save(); sys.exit(3)
    for m in a.models:  # page-cache pre-read (not timed)
        for f in paths[m]:
            with open(f, "rb") as fh:
                while fh.read(1 << 24):
                    pass
    return paths, caps


# ---------------------------------------------------------------- 1. op tests
def optests(a, st, O):
    res = {}
    for be in st["build"]:
        b = st["build"][be]["bin"]; tbo = os.path.join(b, "test-backend-ops")
        if be == "vk":
            cfgs = [("mmf_unset", "MUL_MAT_FUSION", None, ""), ("mmf_on", "MUL_MAT_FUSION", None, "1"),
                    ("mmid_on", "MUL_MAT_ID", None, "1"), ("mm_q4k_on", "MUL_MAT", "type_a=q4_K", "1")]
        else:
            cfgs = [("hc_unset", "HC_MIX2", None, ""), ("hc_r4", "HC_MIX2", None, "4"), ("hc_r8", "HC_MIX2", None, "8")]
        for tag, op, prm, val in cfgs:
            e = R.apply_env(lib_env(be, st), {SW[be]: val})
            cmd = [tbo, "test", "-b", DEV[be], "-o", op] + (["-p", prm] if prm else [])
            rc, txt, s = run(cmd, e, os.path.join(O, "optest_%s_%s.log" % (be, tag)), 2400)
            m = re.search(r"(\d+)/(\d+) tests passed", txt)
            fails = [ln.strip()[:300] for ln in txt.splitlines() if re.search(r"^\s+%s\(.*\):.*\b(FAIL|ERR)" % re.escape(op), ln)]
            el = eng_lines(be, txt)
            d = {"op": op, "val": val, "rc": rc, "s": s, "passed": m.group(0) if m else None, "fail": fails[:10], "engaged": len(el),
                 "engaged_shapes": sorted(set(map(str, el)))[:12], "o1r171_cases": len(re.findall(r"n=(512|704),k=(2048|2816)", txt))}
            d["pass"] = rc == 0 and bool(m) and m.group(1) == m.group(2) and not fails and (val == "" or d["engaged"] > 0)
            res["%s_%s" % (be, tag)] = d
            log("optest", be, tag, {k: d[k] for k in ("rc", "passed", "engaged", "pass")})
        if be == "vk":
            hs = {}
            for val in ("", "1"):
                e = R.apply_env(lib_env(be, st), {SW[be]: val})
                rc, txt, s = run([os.path.join(b, "moe_q8_bitid"), "--backend", DEV[be]], e,
                                 os.path.join(O, "bitid_%s.log" % ("on" if val else "unset")), 2400)
                hs[val] = {"rc": rc, "cases": {ln.split(" hash=")[0]: ln.split(" hash=")[1].split()[0] for ln in txt.splitlines() if ln.startswith("case ")},
                           "engaged": len(eng_lines(be, txt))}
            a0, a1 = hs[""]["cases"], hs["1"]["cases"]
            same = [k for k in a0 if a1.get(k) == a0[k]]; diff = [k for k in a0 if k in a1 and a1[k] != a0[k]]
            res["vk_bitid"] = {"rc": [hs[""]["rc"], hs["1"]["rc"]], "cases": len(a0), "identical": len(same), "differ": len(diff),
                               "differ_sample": diff[:12], "engaged_on": hs["1"]["engaged"], "engaged_unset": hs[""]["engaged"],
                               "n_tok9_identical": all(a1.get(k) == a0[k] for k in a0 if "n_tok=9 " in k + " "),
                               "pass": hs[""]["rc"] == 0 and hs["1"]["rc"] == 0 and len(a0) > 0 and len(a1) == len(a0) and hs["1"]["engaged"] > 0
                               and hs[""]["engaged"] == 0}
            log("bitid", {k: v for k, v in res["vk_bitid"].items() if k != "differ_sample"})
    return res


# ---------------------------------------------------------------- 2. logit check
def ppl_text(O):
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    p = os.path.join(O, "kld_text.txt")
    open(p, "w", encoding="utf-8").write(P["rounds"][0]["pp8k"])
    return p


def kld(a, st, paths, O):
    c = str(a.ppl_ctx)
    txt_f = ppl_text(O); res = {}
    kd = os.path.join(O, "kld"); os.makedirs(kd, exist_ok=True)
    for be in st["build"]:
        ppl = os.path.join(st["build"][be]["bin"], "llama-perplexity")
        for m in (a.models if be == "vk" else ["q4"]):
            if m not in paths:
                continue
            for ub in a.ubs:
                base = ["-m", paths[m][0], "-f", txt_f, "-c", c, "--chunks", "2", "-b", str(ub), "-ub", str(ub), "-ngl", "99", "-fa", "on"]
                runs = {}
                for tag in ["A", "A2"] + [x for x in ARMS[be] if x != "A"]:
                    arm = "A" if tag == "A2" else tag
                    bf = os.path.join(kd, "%s_%s_ub%d_%s.bin" % (be, m, ub, tag))
                    e = R.apply_env(lib_env(be, st), {SW[be]: ARMS[be][arm]})
                    rc, out, s = run([ppl] + base + ["--kl-divergence-base", bf], e, bf[:-4] + ".log", 2400)
                    h = hashlib.sha256(open(bf, "rb").read()).hexdigest() if os.path.exists(bf) else None
                    pm = re.search(r"Final estimate: PPL = ([\d.]+)", out)
                    runs[tag] = {"rc": rc, "s": s, "sha": h, "ppl": float(pm.group(1)) if pm else None, "engaged": len(eng_lines(be, out)),
                                 "eng_ntok": sorted({g[-1] if be == "vk" else g[0] for g in eng_lines(be, out)})}
                r = {"runs": runs, "deterministic": runs["A"]["sha"] is not None and runs["A"]["sha"] == runs["A2"]["sha"]}
                for x in ARMS[be]:
                    if x == "A":
                        continue
                    r[x] = {"identical": runs[x]["sha"] is not None and runs[x]["sha"] == runs["A"]["sha"], "engaged": runs[x]["engaged"] > 0}
                    if not r[x]["identical"] and runs[x]["sha"]:
                        e = R.apply_env(lib_env(be, st), {SW[be]: ARMS[be][x]})
                        lf = os.path.join(kd, "%s_%s_ub%d_%s_vsA.log" % (be, m, ub, x))
                        rc, out, s = run([ppl] + base + ["--kl-divergence-base", os.path.join(kd, "%s_%s_ub%d_A.bin" % (be, m, ub)), "--kl-divergence"],
                                         e, lf, 2400)
                        for k, rx in KLD_RE.items():
                            mm = re.search(rx, out)
                            r[x][k] = float(mm.group(1)) if mm else None
                res["%s/%s/ub%d" % (be, m, ub)] = r
                log("kld", be, m, ub, json.dumps(r)[:600])
                for f in glob.glob(os.path.join(kd, "%s_%s_ub%d_*.bin" % (be, m, ub))):
                    os.remove(f)  # 60-130 MB each; the sha is kept
    return res


# ---------------------------------------------------------------- 3. speed
def speed(a, st, paths, caps, O):
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    prompt = P["rounds"][0]["pp512"] + "\n\nReply with one word."
    res = {}
    for (be, m), cap in caps.items():
        arms = ARMS[be]
        blocks = a.blocks_q4 if m == "q4" else a.blocks
        pat = "ABBA" if be == "vk" else "ABCCBA"
        plan = [("w0", "A")] + [(None, x) for _ in range(blocks) for x in pat] + [("aa0", "A"), ("aa1", "A")]
        env0 = lib_env(be, st)
        env0.update({k: v for k, v in cap["env"].items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_", "RADV_", "MESA_"))})
        env0.pop(SW[be], None)
        cmd = [os.path.join(st["build"][be]["bin"], "llama-server"), "-m", paths[m][0], "--host", "127.0.0.1", "--port", str(R.PORT)] + cap["argv"]
        runs = []
        for i, (tag, arm) in enumerate(plan):
            t = "%s_%s_%s" % (be, m, tag or "ab%02d_%s" % (i, arm))
            r = R.one_run(t, cmd, R.apply_env(env0, {SW[be]: arms[arm]}), prompt, O, 1500, pp_tokens=2, decode=D0)
            txt = open(os.path.join(O, r["log"]), encoding="utf-8", errors="replace").read()
            el = eng_lines(be, txt)
            r.update({"arm": arm, "role": "warm" if tag == "w0" else ("aa" if tag else "abba"), "engaged": len(el),
                      "eng_ntok": sorted({g[-1] if be == "vk" else g[0] for g in el}), "eng_r": sorted({g[1] for g in el}) if be == "hip" else None})
            r.pop("engagement", None)
            runs.append(r)
            json.dump(runs, open(os.path.join(O, "runs_%s_%s.json" % (be, m)), "w", encoding="utf-8"), indent=1)
        res["%s/%s" % (be, m)] = {"cmd": cmd, "env": {k: env0[k] for k in env0 if k in cap["env"]}, "pattern": pat, "blocks": blocks, "runs": runs}
    return res


# ---------------------------------------------------------------- analysis (also run standalone by summ171.py)
def med(x):
    return round(statistics.median(x), 3) if x else None


def pct(b, a):
    return round(100.0 * (b / a - 1.0), 2) if a and b else None


def rng(x):
    return round(100.0 * (max(x) - min(x)) / statistics.median(x), 2) if len(x) >= 2 else None


def analyse(res, thr):
    out = {"op": {}, "kld": {}, "speed": {}, "verdict": {}}
    op = res.get("optests") or {}
    for be in ("vk", "hip"):
        keys = [k for k in op if k.startswith(be + "_")]
        if keys:
            out["op"][be] = all(op[k]["pass"] for k in keys)
    # logit gate per backend: deterministic A/A, every switch arm engaged, identical or KLD under the limits
    kl = res.get("kld") or {}
    for key, r in kl.items():
        be = key.split("/")[0]
        g = {"deterministic": r["deterministic"]}
        for x in ARMS[be]:
            if x == "A":
                continue
            rx = r.get(x) or {}
            ok_val = rx.get("identical") or (rx.get("mean") is not None and rx["mean"] <= thr["kld_mean"] and (rx.get("p999") or 0) <= thr["kld_p999"]
                                             and (rx.get("same_top_p") or 0) >= thr["same_top_p"])
            g[x] = {"identical": rx.get("identical"), "engaged": rx.get("engaged"), "kld_mean": rx.get("mean"), "p999": rx.get("p999"),
                    "same_top_p": rx.get("same_top_p"), "ok": bool(ok_val) and bool(rx.get("engaged"))}
        out["kld"][key] = g
    sp = res.get("speed") or {}
    for key, s in sp.items():
        be = key.split("/")[0]
        rs = s["runs"]; ok = [r for r in rs if r.get("status") == "ok"]
        pp = lambda r: (r.get("pp8k") or {}).get("prompt_per_second")  # noqa: E731  (one_run's key; the prompt is pp512 here)
        dd = lambda r: (r.get("d0") or {}).get("predicted_per_second")  # noqa: E731
        ab = [r for r in rs if r["role"] == "abba"]
        aa = [r for r in ok if r["role"] == "aa"]
        e = {"harness_ok": len(ab) > 0 and all(r.get("status") == "ok" for r in ab)}
        A_d = [dd(r) for r in ok if r["arm"] == "A" and r["role"] == "abba"]
        A_all = A_d + [dd(r) for r in aa]
        A_p = [pp(r) for r in ok if r["arm"] == "A" and r["role"] in ("abba", "aa")]
        e["aa_spread_pct"] = round(abs(pct(dd(aa[1]), dd(aa[0]))), 2) if len(aa) == 2 and dd(aa[0]) and dd(aa[1]) else None
        e["A_d0"] = [round(x, 2) for x in A_d if x]; e["A_d0_range_pct"] = rng([x for x in A_all if x])
        md5 = lambda arm, k: sorted({(r.get(k) or {}).get("text_md5") for r in ok if r["arm"] == arm})  # noqa: E731
        e["greedy_A"] = {k: md5("A", k) for k in ("pp8k", "d0")}
        for x in ARMS[be]:
            if x == "A":
                continue
            X_d = [dd(r) for r in ok if r["arm"] == x]
            X_p = [pp(r) for r in ok if r["arm"] == x]
            pat = s["pattern"]; n = len(pat)
            blocks = []
            for bi in range(s["blocks"]):
                blk = ab[n * bi: n * bi + n]
                if all(r.get("status") == "ok" for r in blk):
                    sa = statistics.mean(dd(r) for r in blk if r["arm"] == "A"); sx = statistics.mean(dd(r) for r in blk if r["arm"] == x)
                    blocks.append(pct(sx, sa))
            d = {"d0": [round(v, 2) for v in X_d if v], "d0_delta_pct": pct(med(X_d), med(A_d)), "block_delta_pct": blocks,
                 "pp_delta_pct": pct(med(X_p), med(A_p)),
                 "accept": [((r.get("d0") or {}).get("draft_n_accepted"), (r.get("d0") or {}).get("draft_n")) for r in ok if r["arm"] == x][:6],
                 "engaged_all": all(r["engaged"] > 0 for r in rs if r["arm"] == x), "eng_ntok": sorted({t for r in rs if r["arm"] == x for t in r["eng_ntok"]}),
                 "greedy_same": all(md5(x, k) == e["greedy_A"][k] and len(e["greedy_A"][k]) == 1 for k in ("pp8k", "d0"))}
            noise = max(thr["min_gain_pct"][be], e["aa_spread_pct"] or 0, e["A_d0_range_pct"] or 0)
            dl = d["d0_delta_pct"]
            d["win"] = dl is not None and dl >= noise and len(blocks) == s["blocks"] and all(b is not None and b > 0 for b in blocks)
            d["loss"] = dl is not None and dl < -max(2.0, e["A_d0_range_pct"] or 0)
            d["pp_regress"] = d["pp_delta_pct"] is not None and d["pp_delta_pct"] < -max(2.0, rng([v for v in A_p if v]) or 0)
            d["noise_pct"] = round(noise, 2)
            e[x] = d
        e["A_engaged_any"] = any(r["engaged"] > 0 for r in rs if r["arm"] == "A")
        out["speed"][key] = e
    # verdict per item
    for be, item in (("vk", "32a"), ("hip", "32b")):
        if be not in out["op"]:
            out["verdict"][item] = "NOT_RUN"
            continue
        kk = [v for k, v in out["kld"].items() if k.startswith(be + "/")]
        ss = {k: v for k, v in out["speed"].items() if k.startswith(be + "/")}
        correct = out["op"][be] and bool(kk) and all(v["deterministic"] and all(v[x]["ok"] for x in v if x != "deterministic") for v in kk)
        harness = any(not v["harness_ok"] or v["A_engaged_any"] for v in ss.values())
        arms = [x for x in ARMS[be] if x != "A"]
        eng = all(v[x]["engaged_all"] for v in ss.values() for x in arms) if ss else False
        greedy = all(v[x]["greedy_same"] for v in ss.values() for x in arms) if ss else False
        wins = {k: [x for x in arms if v[x]["win"]] for k, v in ss.items()}
        loss = any(v[x]["loss"] or v[x]["pp_regress"] for v in ss.values() for x in arms)
        if harness or not ss:
            vd = "HARNESS_ERROR"
        elif not eng:
            vd = "VOID (switch did not engage on the real load)"
        elif not correct:
            vd = "FAIL (correctness)"
        elif loss:
            vd = "FAIL (speed or prefill regression)"
        elif any(wins.values()):
            vd = "PASS (win on %s)" % ", ".join("%s:%s" % (k, "+".join(w)) for k, w in wins.items() if w)
        else:
            vd = "CORRECT, NO WIN (delta inside noise or below the bar)"
        out["verdict"][item] = vd
        out["verdict"][item + "_greedy_identical"] = greedy
        out["verdict"][item + "_bit_identical_model"] = all(all(v[x].get("identical") for x in v if x != "deterministic") for v in kk) if kk else None
    return out


THR = {"kld_mean": 5e-5, "kld_p999": 2e-3, "same_top_p": 99.0, "min_gain_pct": {"vk": 2.0, "hip": 1.0}}


def report(res, an, O, name="ab171.md"):
    L = ["# o1 r171 AMD verify: 32a %s | 32b %s" % (an["verdict"].get("32a"), an["verdict"].get("32b")), "",
         "verdicts: %s" % json.dumps(an["verdict"]), "", "thresholds: %s" % json.dumps(THR), "", "## op tests"]
    for k, d in (res.get("optests") or {}).items():
        L.append("- %s: %s" % (k, json.dumps({x: d.get(x) for x in ("passed", "engaged", "identical", "differ", "cases", "pass") if x in d})))
    L += ["", "## logits (perplexity base files; KLD vs A when not identical)"]
    for k, v in an["kld"].items():
        L.append("- %s: %s" % (k, json.dumps(v)))
    L += ["", "## speed (Studio Auto argv; d0 = 256-token decode tok/s, medians)"]
    for k, v in an["speed"].items():
        L.append("- %s: A d0 %s (range %s%%, A/A %s%%)" % (k, v["A_d0"], v["A_d0_range_pct"], v["aa_spread_pct"]))
        for x in ("B", "C"):
            if x in v:
                d = v[x]
                L.append("  - %s: d0 %s delta %s%% blocks %s (noise %s%%) win %s loss %s | pp delta %s%% | engaged %s n_tok %s | greedy same %s | accept %s" % (
                    x, d["d0"], d["d0_delta_pct"], d["block_delta_pct"], d["noise_pct"], d["win"], d["loss"], d["pp_delta_pct"],
                    d["engaged_all"], d["eng_ntok"], d["greedy_same"], d["accept"][:3]))
    open(os.path.join(O, name), "w", encoding="utf-8").write("\n".join(L) + "\n")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--backends", default="vk,hip")
    ap.add_argument("--models", default="q4,g26,ink")
    ap.add_argument("--ubs", default="1,4")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--blocks-q4", type=int, default=3)
    ap.add_argument("--gfx", default="gfx1151")
    ap.add_argument("--models-dir", default="", help="reuse model files already on the box (sha256 checked)")
    ap.add_argument("--torch-index", default="", help="ROCm torch index for the Studio capture venv (default: the gfx1151 ones)")
    ap.add_argument("--skip", default="", help="comma list of phases to skip: op,kld,speed")
    ap.add_argument("--dry", default="", help="harness check only: JSON with build / paths / caps (skips downloads, builds, capture)")
    ap.add_argument("--d0-tokens", type=int, default=256)
    ap.add_argument("--ppl-ctx", type=int, default=512)
    a = ap.parse_args()
    a.backends = [x for x in a.backends.split(",") if x]; a.models = [x for x in a.models.split(",") if x]
    a.ubs = [int(x) for x in a.ubs.split(",") if x]; skip = set(a.skip.split(","))
    if a.torch_index:
        K.TORCH_IDX = [a.torch_index]
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    st = {"notes": [], "outcome": "NOT_RUN", "args": vars(a)}
    sp = os.path.join(O, "status.json")
    save = lambda: json.dump(st, open(sp, "w", encoding="utf-8"), indent=1, default=str)  # noqa: E731
    save()
    global D0
    D0 = (D0[0], a.d0_tokens)
    if a.dry:
        dj = json.load(open(a.dry, encoding="utf-8"))
        st["build"] = dj["build"]; paths = dj["paths"]
        caps = {tuple(k.split("/")): v for k, v in dj["caps"].items()}
        st["notes"].append("DRY harness check: %s" % a.dry)
    else:
        paths, caps = setup(a, W, O, st, save)
    res = {"build": st["build"], "patch_sha256": st.get("patch_sha256"), "studio_commit": st.get("studio_commit"), "notes": st["notes"]}
    if "op" not in skip:
        res["optests"] = optests(a, st, O); save()
    if "kld" not in skip:
        res["kld"] = kld(a, st, paths, O); save()
    if "speed" not in skip:
        res["speed"] = speed(a, st, paths, caps, O); save()
    json.dump(res, open(os.path.join(O, "ab171_raw.json"), "w", encoding="utf-8"), indent=1, default=str)
    an = analyse(res, THR)
    json.dump(an, open(os.path.join(O, "ab171.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(report(res, an, O)), flush=True)
    st["outcome"] = an["verdict"]; save()
    harness = any("HARNESS" in str(v) for v in an["verdict"].values())
    print("=== AB171 DONE %s ===" % json.dumps(an["verdict"]), flush=True)
    sys.exit(4 if harness else 0)


if __name__ == "__main__":
    main()
