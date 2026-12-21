#!/usr/bin/env python3
"""r248.py: queue row 248, g15 r40 40a GGML_HIP_MMVQ_MULTI=1, on one AMD box (AMD CI gfx1151 Linux / Windows 11, or a DEGIMA pod).
Stdlib only, no token. One build serves every arm (switch unset = stock path).

0. Setup in parallel: model downloads at pinned revisions (sha256 = LFS, model_sha.json); Linux: build248.sh (r14.2 release source +
   40a, git apply --check); Windows: the prebuilt dir from the build job (--bin) + TheRock runtime DLLs.
1. Op gate: test-backend-ops test -b ROCm0 -o MUL_MAT_VEC_MULTI, switch unset and =1 (engagement WARN line counted).
2. A/B: arms OFF (unset) / ON (=1) / OFF_aa (unset), h8bench rotation (round r starts at arm r mod 3), fresh server per launch,
   --rounds rounds, scenarios d0 / chat / d16k, greedy (temperature 0, seed 1), Studio argv from caps.json (launch-plan harness).
Outputs out/r248.json + out/r248.md. Exit 0 = analysis complete, 3 = NOT_RUN (setup), 4 = harness error.

  python -u r248.py --work DIR --os linux|windows [--bin DIR] [--models ink,g26,q4] [--rounds 4]
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, statistics, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
SW = "GGML_HIP_MMVQ_MULTI"
ENG = re.compile(r"ggml_cuda_mmvq_multi: GGML_HIP_MMVQ_MULTI engaged \(n=(\d+), type=(\S+), K=(\d+), ncols=(\d+)\)")
ARMS = [("OFF", None), ("ON", "1"), ("OFF_aa", None)]
EX = {"chat_template_kwargs": {"enable_thinking": False}}
MODELS = {
    "ink": [("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", p) for p in
            ("Inkling-2-Mini-UD-Q4_K_XL.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf", "mmproj-F16.gguf")],
    "g26": [("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", p) for p in
            ("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "mtp-gemma-4-26B-A4B-it.gguf", "mmproj-F16.gguf")],
    "q4": [("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad", p) for p in
           ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            "mmproj-F16.gguf")],
}
ROCM_VER = "10.3.0a20261107"
PORT = int(os.environ.get("R248_PORT", "18431"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for _ in range(8):
        try:
            h = hashlib.sha256(); n = 0; t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD %s got %s want %s" % (url, h.hexdigest(), sha); continue
            open(dest + ".ok", "w").close()
            return "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t0)
        except Exception as e:  # noqa: BLE001
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def run(cmd, env, out, timeout):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, encoding="utf-8", errors="replace")
        txt, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired as te:
        txt, rc = "TIMEOUT %s" % te, -9
    open(out, "w", encoding="utf-8").write(txt)
    return rc, txt, round(time.time() - t0, 1)


def rocm_rt(W, O):
    R = os.path.join(W, "rocm_rt"); tgz = os.path.join(W, "rocm_rt.tar.gz")
    if not os.path.isdir(os.path.join(R, "bin")):
        os.makedirs(R, exist_ok=True)
        url = "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-%s.tar.gz" % ROCM_VER
        r1 = subprocess.run(["curl.exe", "-fL", "--retry", "5", "-s", "-S", "-o", tgz, url], capture_output=True, text=True, timeout=3600)
        r2 = subprocess.run(["tar.exe", "-xzf", tgz, "-C", R, "--strip-components=1"], capture_output=True, text=True, timeout=3600)
        try:
            os.remove(tgz)
        except Exception:  # noqa: BLE001
            pass
        open(os.path.join(O, "rocm_rt.txt"), "w", encoding="utf-8").write("TheRock %s curl rc %s tar rc %s %s\n" % (
            ROCM_VER, r1.returncode, r2.returncode, (r1.stderr + r2.stderr)[-800:]))
    return os.path.join(R, "bin")


def base_env(st):
    e = dict(os.environ)
    e.pop(SW, None)
    dirs = [st["bin"]] + [d for d in st.get("libdirs", []) if d]
    k = "PATH" if WIN else "LD_LIBRARY_PATH"
    e[k] = os.pathsep.join(dirs + [e.get(k, "")])
    return e


def with_sw(env, val):
    e = dict(env)
    e.pop(SW, None)
    if val is not None:
        e[SW] = val
    return e


# ---------------------------------------------------------------- setup
def setup(a, W, O, st, save):
    sh = json.load(open(os.path.join(HERE, "model_sha.json"), encoding="utf-8"))
    paths = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(6) as ex:
        futs = []
        for m in a.models:
            md = os.path.join(a.models_dir or os.path.join(W, "m"), m)
            paths[m] = [os.path.join(md, os.path.basename(p)) for _, _, p in MODELS[m]]
            for repo, rev, p in MODELS[m]:
                futs.append(ex.submit(fetch, "https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, p), os.path.join(md, os.path.basename(p)),
                                      sh["%s@%s/%s" % (repo, rev, p)][0]))
        if WIN:
            bf = ex.submit(rocm_rt, W, O)
        else:
            env = dict(os.environ); env["GFX"] = a.gfx
            bf = ex.submit(subprocess.run, ["bash", os.path.join(HERE, "build248.sh"), W], capture_output=True, text=True, timeout=5400,
                           encoding="utf-8", errors="replace", env=env)
        bad = []
        for f in futs:
            try:
                log(f.result())
            except Exception as e:  # noqa: BLE001
                bad.append(str(e)); log("FETCH FAILED", e)
        br = bf.result()
    if WIN:
        st["bin"] = a.bin; st["libdirs"] = [br]
    else:
        open(os.path.join(O, "build248.stdout.txt"), "w", encoding="utf-8").write(br.stdout + br.stderr)
        log("build248 rc", br.returncode, br.stdout[-800:])
        if br.returncode != 0:
            st["notes"].append("NOT RUN: build failed: %s" % (br.stdout + br.stderr)[-600:]); save(); sys.exit(3)
        b = json.load(open(os.path.join(O, "build.json"), encoding="utf-8"))
        st["bin"] = b["bin"]; st["libdirs"] = [b["lib"]]; st["build"] = b
    st["setup_s"] = round(time.time() - t0); st["model_paths"] = paths
    if bad:
        st["notes"].append("NOT RUN: downloads failed: %s" % bad[:3]); save(); sys.exit(3)
    srv = os.path.join(st["bin"], "llama-server" + EXE)
    rc, txt, _ = run([srv, "--list-devices"], base_env(st), os.path.join(O, "devices.txt"), 300)
    log("devices rc", rc, txt[-600:])
    if "ROCm0" not in txt:
        st["notes"].append("NOT RUN: llama-server lists no ROCm0"); save(); sys.exit(3)
    for m in a.models:  # page-cache pre-read (not timed)
        for f in paths[m]:
            with open(f, "rb") as fh:
                while fh.read(1 << 24):
                    pass
    save()
    return paths


# ---------------------------------------------------------------- 1. op gate
def optests(st, O):
    res = {}
    tbo = os.path.join(st["bin"], "test-backend-ops" + EXE)
    for tag, val in (("off", None), ("on", "1")):
        rc, txt, s = run([tbo, "test", "-b", "ROCm0", "-o", "MUL_MAT_VEC_MULTI"], with_sw(base_env(st), val),
                         os.path.join(O, "optest_%s.log" % tag), 3600)
        m = re.search(r"(\d+)/(\d+) tests passed", txt)
        fails = [ln.strip()[:300] for ln in txt.splitlines() if re.search(r"MUL_MAT_VEC_MULTI\(.*\b(FAIL|ERR)", ln)]
        el = ENG.findall(txt)
        d = {"val": val, "rc": rc, "s": s, "passed": m.group(0) if m else None, "fail": fails[:10], "engaged": len(el),
             "engaged_lines": sorted(set(map(str, el)))[:8], "backend_ok": bool(re.search(r"Backend ROCm0:.*OK", txt)) or "OK" in txt[-400:]}
        d["pass"] = rc == 0 and bool(m) and m.group(1) == m.group(2) and int(m.group(2)) > 0 and not fails and (val is None or d["engaged"] > 0)
        if val is None:
            d["pass"] = d["pass"] and d["engaged"] == 0
        res[tag] = d
        log("optest", tag, {k: d[k] for k in ("rc", "passed", "engaged", "pass")})
    return res


# ---------------------------------------------------------------- 2. A/B
def plan(a, st, paths, O):
    caps = json.load(open(os.path.join(HERE, "caps.json"), encoding="utf-8"))["caps"]
    groups = []
    for m in a.models:
        c = caps["%s/%s" % ("windows" if WIN else "linux", m)]
        md = os.path.dirname(paths[m][0])
        argv = [x.replace("{m}", md) for x in c["argv"]]
        arms = []
        for name, val in ARMS:
            env = {k: v for k, v in c["env"].items()}
            if WIN:
                env["PATH"] = os.pathsep.join([st["bin"]] + st["libdirs"] + [os.environ.get("PATH", "")])
            else:
                env["LD_LIBRARY_PATH"] = os.pathsep.join([st["bin"]] + st["libdirs"] + [os.environ.get("LD_LIBRARY_PATH", "")])
            arm = {"name": name, "cmd": [os.path.join(st["bin"], "llama-server" + EXE), "-m", paths[m][0], "--host", "127.0.0.1",
                                         "--port", str(PORT)] + argv,
                   "port": PORT, "ready_s": 1200, "extra_body": EX, "env": env, "files": paths[m], "studio_warm": True}
            if val is not None:
                arm["env"][SW] = val
            arms.append(arm)
        groups.append({"name": m, "arms": arms})
        log(m, " ".join(arms[0]["cmd"]), c["env"])
    pl = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": a.rounds, "groups": groups, "scens": a.scens,
          "mem": "none" if WIN else "amdgpu", "idle_mib": 10 ** 9}
    pp = os.path.join(O, "plan.json")
    json.dump(pl, open(pp, "w", encoding="utf-8"), indent=1)
    return pp


def bench(pp, O):
    e = dict(os.environ); e.pop(SW, None); e.pop("QB_NDEC", None)
    return subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")], env=e)


# ---------------------------------------------------------------- analysis (standalone: r248.py --analyse OUTDIR)
def med(x):
    x = [v for v in x if v is not None]
    return statistics.median(x) if x else None


def pct(b, a):
    return round(100.0 * (b / a - 1.0), 2) if a and b else None


def analyse(O, models, scens):
    out = {"models": {}}
    for m in models:
        d = os.path.join(O, "bench", m)
        rf = os.path.join(d, "rows.jsonl")
        if not os.path.exists(rf):
            out["models"][m] = {"error": "no rows"}; continue
        rows = [json.loads(ln) for ln in open(rf, encoding="utf-8") if ln.strip()]
        r = {"launch_status": {}, "cells": {}, "md5": {}, "engagement": {}}
        for x in rows:
            if x["status"] not in ("ok", "peak"):
                r["launch_status"].setdefault(x["arm"], []).append(x["status"])
        per = {}  # (arm, scen, round) -> per-launch decode tok/s (chat: mean of turns); md5 per turn
        md5 = {}
        pp = {}
        for x in rows:
            if x["status"] != "ok":
                continue
            per.setdefault((x["arm"], x["scen"], x["round"]), []).append(x.get("dec"))
            md5[(x["arm"], x["scen"], x["round"], x.get("turn", 0))] = hashlib.md5((x.get("text") or "").encode("utf-8")).hexdigest()
            if x["scen"] == "d16k":
                pp[(x["arm"], x["round"])] = x.get("pp")
        rounds = sorted({k[2] for k in per})
        for s in scens:
            v = {}
            for arm, _ in ARMS:
                v[arm] = [round(statistics.mean([y for y in per.get((arm, s, rr), []) if y]), 3) if any(per.get((arm, s, rr), [])) else None
                          for rr in rounds]
            mo, mn, ma = med(v["OFF"]), med(v["ON"]), med(v["OFF_aa"])
            offs = [y for y in v["OFF"] + v["OFF_aa"] if y]
            paired = []
            for i in range(len(rounds)):
                ref = [y for y in (v["OFF"][i], v["OFF_aa"][i]) if y]
                if ref and v["ON"][i]:
                    paired.append(pct(v["ON"][i], statistics.mean(ref)))
            c = {"per_round": v, "OFF": mo, "ON": mn, "OFF_aa": ma, "delta_on_pct": pct(mn, mo), "delta_on_vs_offpool_pct": pct(mn, med(offs)),
                 "aa_pct": pct(ma, mo), "off_pool_range_pct": round(100.0 * (max(offs) - min(offs)) / statistics.median(offs), 2) if len(offs) > 1 else None,
                 "paired_round_delta_pct": paired, "paired_median_pct": round(statistics.median(paired), 2) if paired else None}
            aa = abs(c["aa_pct"] or 0)
            dl = c["delta_on_vs_offpool_pct"]
            c["win_3pct_beyond_aa"] = dl is not None and dl >= aa + 3.0
            c["slower_beyond_aa"] = dl is not None and dl < -max(aa, 1.0)
            r["cells"][s] = c
        r["d16k_prefill"] = {arm: med([pp.get((arm, rr)) for rr in rounds]) for arm, _ in ARMS}
        r["d16k_prefill_delta_pct"] = pct(r["d16k_prefill"]["ON"], r["d16k_prefill"]["OFF"])
        keys = sorted({k[1:] for k in md5})
        same = lambda a1, a2: [k for k in keys if (a1,) + k in md5 and (a2,) + k in md5 and md5[(a1,) + k] == md5[(a2,) + k]]  # noqa: E731
        both = lambda a1, a2: [k for k in keys if (a1,) + k in md5 and (a2,) + k in md5]  # noqa: E731
        r["md5"] = {"ON_vs_OFF": "%d/%d" % (len(same("ON", "OFF")), len(both("ON", "OFF"))),
                    "OFF_vs_OFF_aa": "%d/%d" % (len(same("OFF", "OFF_aa")), len(both("OFF", "OFF_aa"))),
                    "ON_vs_OFF_aa": "%d/%d" % (len(same("ON", "OFF_aa")), len(both("ON", "OFF_aa"))),
                    "differ_ON_OFF": [list(k) for k in both("ON", "OFF") if md5[("ON",) + k] != md5[("OFF",) + k]][:12]}
        for arm, _ in ARMS:
            logs = sorted(glob.glob(os.path.join(d, "srv_%s_r*.log" % arm)))
            hits = []
            for lf in logs:
                t = open(lf, encoding="utf-8", errors="replace").read()
                hits.append(len(ENG.findall(t)))
                if arm == "ON" and ENG.search(t) and "first_line" not in r["engagement"]:
                    r["engagement"]["first_line"] = ENG.search(t).group(0)
                    r["engagement"]["shapes"] = sorted(set(map(str, ENG.findall(t))))[:8]
            r["engagement"][arm] = hits
        r["engaged_all_on"] = bool(r["engagement"].get("ON")) and all(h > 0 for h in r["engagement"]["ON"])
        r["engaged_any_off"] = any(h > 0 for arm in ("OFF", "OFF_aa") for h in r["engagement"].get(arm, []))
        out["models"][m] = r
    return out


def report(st, an, O):
    L = ["# row 248 (g15 r40 40a GGML_HIP_MMVQ_MULTI) %s" % ("Windows" if WIN else "Linux"), "",
         "runner %s; bin %s; notes %s" % (os.environ.get("RUNNER_NAME", "?"), st.get("bin"), st.get("notes")), "", "## op gate"]
    for k, d in (st.get("optests") or {}).items():
        L.append("- %s: %s" % (k, json.dumps({x: d.get(x) for x in ("rc", "passed", "engaged", "engaged_lines", "fail", "pass")})))
    L += ["", "## A/B (decode tok/s, client clock; per-launch, median over rounds)"]
    for m, r in an["models"].items():
        if "error" in r:
            L.append("- %s: %s" % (m, r["error"])); continue
        L.append("### %s  md5 %s  engaged ON %s OFF-any %s  launch errors %s  d16k prefill %s (ON %s%%)" % (
            m, json.dumps(r["md5"]), r["engagement"].get("ON"), r["engaged_any_off"], r["launch_status"], r["d16k_prefill"], r["d16k_prefill_delta_pct"]))
        L.append("| scen | OFF | ON | OFF_aa | ON vs OFF | ON vs OFF pool | A/A | paired median | win | slower |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for s, c in r["cells"].items():
            L.append("| %s | %s | %s | %s | %s%% | %s%% | %s%% | %s%% | %s | %s |" % (s, c["OFF"], c["ON"], c["OFF_aa"], c["delta_on_pct"],
                     c["delta_on_vs_offpool_pct"], c["aa_pct"], c["paired_median_pct"], c["win_3pct_beyond_aa"], c["slower_beyond_aa"]))
        L.append("engagement first line: %s" % r["engagement"].get("first_line"))
    open(os.path.join(O, "r248.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", default="windows" if WIN else "linux")
    ap.add_argument("--bin", default="")
    ap.add_argument("--gfx", default="gfx1151")
    ap.add_argument("--models", default="ink,g26,q4")
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--scens", default="d0,chat,d16k")
    ap.add_argument("--skip", default="")
    ap.add_argument("--analyse", default="", help="OUTDIR: re-run the analysis only")
    a = ap.parse_args()
    a.models = [x for x in a.models.split(",") if x]; a.scens = [x for x in a.scens.split(",") if x]
    if a.analyse:
        an = analyse(a.analyse, a.models, a.scens)
        st = json.load(open(os.path.join(a.analyse, "status.json"), encoding="utf-8"))
        json.dump(an, open(os.path.join(a.analyse, "r248.json"), "w", encoding="utf-8"), indent=1)
        print("\n".join(report(st, an, a.analyse))); return
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    st = {"notes": [], "args": vars(a), "t0": time.time()}
    save = lambda: json.dump(st, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1, default=str)  # noqa: E731
    save()
    paths = setup(a, W, O, st, save)
    if "op" not in a.skip:
        st["optests"] = optests(st, O); save()
    if "bench" not in a.skip:
        pp = plan(a, st, paths, O)
        st["bench_rc"] = bench(pp, O); save()
    an = analyse(O, a.models, a.scens) if "bench" not in a.skip else {"models": {}}
    json.dump(an, open(os.path.join(O, "r248.json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(report(st, an, O)), flush=True)
    st["wall_s"] = round(time.time() - st["t0"]); save()
    print("=== R248 DONE ===", flush=True)
    ok = all(d.get("pass") for d in (st.get("optests") or {}).values())
    sys.exit(0 if ok or "op" in a.skip else 4)


if __name__ == "__main__":
    main()
