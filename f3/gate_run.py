#!/usr/bin/env python3
"""gate_run.py (release gate, AMD CI gfx1151): Studio Auto argv on the published base (R10_st) vs the candidate (U_st), plus the
candidate A/A repeat (U_st_aa) on the primary (first) model. Stdlib only; no token is used or needed.
  python -u gate_run.py --work DIR --os windows|linux --cfg gate_cfg.json [--cand-art PATH] [--dry FAKEDIR --studio-src SRC --fake-caps]
cfg: {leg, backend: hip|vk, base: {tag, url, sha}, cand: {kind: tag|src|art, url?, sha?, file?}, models, aa_model, rounds, scens,
      ready_s, launch_wall_s, req_timeout_s}. Writes out/plan.json, out/bench/<model>/rows.jsonl, out/gate_meta.json, out/status.json."""
import argparse, concurrent.futures as cf, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f3amd as F  # noqa: E402  (fetch / unpack / overlay / probe / capture helpers of the fleet3 kit)

ENVKEEP = ("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_")
SPECOFF = os.environ.get("GATE_SPECOFF", "1") == "1"   # spec-off multi-turn text cell on the primary model (release gate 12-16)
SPEC1 = {"--spec-default", "--spec-draft-sampling-greedy"}


def nospec(argv):   # spec-off: drop every speculative-decoding flag (and its value); same rule as the DEGIMA gplan.py
    o, i = [], 0
    while i < len(argv):
        f = argv[i]
        if f in SPEC1:
            i += 1; continue
        if f.startswith("--spec-") or f in ("--model-draft", "-md", "--draft", "--draft-max", "--draft-min", "--gpu-layers-draft", "-ngld",
                                            "--ctx-size-draft", "-cd", "--device-draft", "-devd", "--cache-type-k-draft", "--cache-type-v-draft"):
            i += 2; continue
        o.append(f); i += 1
    return o


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--cand-art", default="")
    ap.add_argument("--dry", default="")
    ap.add_argument("--studio-src", default="")
    ap.add_argument("--fake-caps", action="store_true", help="dry run only: skip the Studio capture, fixed argv")
    a = ap.parse_args()
    cfg = json.load(open(a.cfg, encoding="utf-8"))
    F.DRY = a.dry or None
    F.load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    vk = cfg["backend"] == "vk"
    models, aa_m = cfg["models"], cfg["aa_model"]
    st = {"leg": cfg["leg"], "os": a.os, "backend": cfg["backend"], "base": cfg["base"], "cand": cfg["cand"], "models": models, "notes": []}
    meta = {"kind": "ci", "leg": cfg["leg"], "backend": cfg["backend"], "cand_arm": "U_st", "base_arm": "R10_st", "aa_arm": "U_st_aa",
            "aa_model": aa_m, "expect": [os.path.join("bench", m) for m in models] + ([os.path.join("specoff", aa_m)] if SPECOFF else []),
            "base": cfg["base"]["tag"], "cand": cfg["cand"]}
    json.dump(meta, open(os.path.join(O, "gate_meta.json"), "w", encoding="utf-8"), indent=1)

    def done(rc, why=None):
        if why:
            st["notes"].append(why); log("STOP:", why)
        json.dump(st, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
        print("=== GATE_RUN DONE rc=%s ===" % rc, flush=True)
        sys.exit(rc)

    B, C = cfg["base"], cfg["cand"]
    jobs = [(B["url"], os.path.join(W, "dl", os.path.basename(B["url"])), B["sha"])]
    if C["kind"] == "tag":
        jobs.append((C["url"], os.path.join(W, "dl", os.path.basename(C["url"])), C["sha"]))
    mj, links = F.model_jobs(W, models, False)
    t0 = time.time()
    with cf.ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(F.fetch, *j) for j in jobs + mj]
        cap = None if a.fake_caps else ex.submit(F.capture_python, W, O)
        for f in futs:
            try:
                log(f.result())
            except Exception as e:
                st["notes"].append("fetch failed: %s" % e); log("FETCH FAILED", e)
        cap_py, cap_gpu = cap.result() if cap else (sys.executable, None)
    for s_, d_ in links:
        os.makedirs(os.path.dirname(d_), exist_ok=True); F.link(s_, d_)
    log("downloads + installs done in %.0f s" % (time.time() - t0))
    bins = {}
    try:
        bins["base"] = F.unpack(jobs[0][1], os.path.join(W, "bins", "base"))
    except Exception as e:
        done(3, "base unpack failed: %s" % e)
    try:
        if C["kind"] == "tag":
            bins["cand"] = F.unpack(jobs[1][1], os.path.join(W, "bins", "cand"))
        elif C["kind"] == "art":
            p = os.path.join(HERE, C["file"])
            if C.get("parts") and not os.path.exists(p):   # split under the branch file cap at staging: join here
                with open(p, "wb") as fo:
                    for i in range(C["parts"]):
                        fo.write(open(os.path.join(HERE, "%s.part%02d" % (C["file"], i)), "rb").read())
            got = F.hashlib.sha256(open(p, "rb").read()).hexdigest()
            if got != C["sha"]:
                done(3, "cand artifact sha %s != %s" % (got, C["sha"]))
            bins["cand"] = F.unpack(p, os.path.join(W, "bins", "cand"))
        else:  # src: the build job's llama-server + own libs overlaid on the base bundle (same ROCm runtime as base)
            if not (a.cand_art and os.path.exists(a.cand_art)):
                done(3, "cand build artifact missing: %r (build job failed?)" % a.cand_art)
            bins["cand"] = F.overlay_r11(W, O, bins["base"], a.cand_art)
            shutil.copy(os.path.join(O, "r11_overlay.txt"), os.path.join(O, "cand_overlay.txt"))
    except SystemExit:
        raise
    except Exception as e:
        done(3, "cand unpack failed: %s" % e)
    for k in ("base", "cand"):
        out = F.probe(k, bins[k], O)
        gpu = F.DRY is not None or F.has_gpu(out, vk=vk)
        st["%s_gpu" % k] = gpu
        if not gpu and k == "base":
            done(3, "base lists no %s device: host cannot judge" % ("Vulkan" if vk else "ROCm"))
        if not gpu:
            st["notes"].append("cand lists no GPU device (kept: its rows will show it)")
    vl = lambda k: [x for x in open(os.path.join(O, "version_%s.txt" % k), encoding="utf-8").read().splitlines() if x.startswith("version")]  # noqa: E731
    st["base_version"], st["cand_version"] = vl("base"), vl("cand")
    if st["base_version"] == st["cand_version"] and C["kind"] != "tag":
        st["notes"].append("WARNING: cand --version equals base (overlay may not have engaged)")
    # ---- Studio Auto argv per (model, binary): what an installed Studio launches with each prebuilt
    caps = {}
    if a.fake_caps:
        for m in models:
            caps[m] = {k: {"argv": ["-ngl", "99", "-c", "8192", "--parallel", "1"], "env": {}} for k in ("cand", "base")}
    else:
        src = a.studio_src or os.path.join(W, "unsloth")
        try:
            if not a.studio_src:
                subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
            st["studio_commit"] = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
            st["torch_gpu"] = cap_gpu
            pb = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "backend_probe.py"), os.path.join(src, "studio")], capture_output=True,
                                text=True, timeout=900, encoding="utf-8", errors="replace")
            open(os.path.join(O, "studio_backend_probe.txt"), "w", encoding="utf-8").write(pb.stdout + pb.stderr)
            for m in models:
                mp = os.path.join(W, "m", m, os.path.basename(F.MODELS[m][0][2]))
                for k in ("cand", "base"):
                    j = os.path.join(O, "sargv", "%s_%s.json" % (m, k)); os.makedirs(os.path.dirname(j), exist_ok=True)
                    e = F.env_for(bins[k]); e["PYTHONDONTWRITEBYTECODE"] = "1"
                    r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                        "--fakebin", os.path.join(bins[k], "llama-server" + F.EXE), "--model", mp, "--ctx", "0", "--spec", "auto",
                                        "--label", "%s_%s" % (m, k), "--out-json", j], capture_output=True, text=True, env=e, timeout=900,
                                       encoding="utf-8", errors="replace")
                    open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
                    if r.returncode == 0 and os.path.exists(j):
                        rj = json.load(open(j, encoding="utf-8"))
                        if rj.get("argv"):
                            caps.setdefault(m, {})[k] = {"argv": F.clean(rj["argv"], os.path.dirname(mp)), "env": rj.get("env_added") or {}}
                    log("capture", m, k, "rc", r.returncode, " ".join(caps.get(m, {}).get(k, {}).get("argv", ["FAILED"]))[:1500])
        except Exception as e:
            st["notes"].append("studio capture failed: %s" % e); log("studio capture failed", e)
    json.dump(caps, open(os.path.join(O, "STUDIO.json"), "w", encoding="utf-8"), indent=1)
    # ---- plan
    groups, st["argv_differs"] = [], {}
    port = int(os.environ.get("F3_PORT", "18431"))
    for m in models:
        S = caps.get(m, {})
        if not S:
            st["notes"].append("%s: no Studio capture for either binary: model skipped (judge: VOID)" % m); continue
        for k, o in (("cand", "base"), ("base", "cand")):
            if k not in S:
                S[k] = S[o]; st["notes"].append("%s: Studio capture failed for %s, using %s's argv" % (m, k, o))
        st["argv_differs"][m] = S["cand"]["argv"] != S["base"]["argv"]
        md = os.path.join(W, "m", m)
        main_f = os.path.join(md, os.path.basename(F.MODELS[m][0][2]))
        files = [] if F.DRY else [main_f] + [os.path.join(md, f[1]) for f in F.MODELS[m] if f[0] == "S2"]
        arms = []
        for name, k in [("U_st", "cand"), ("R10_st", "base")] + ([("U_st_aa", "cand")] if m == aa_m else []):
            env = {kk: v for kk, v in S[k]["env"].items() if kk.startswith(ENVKEEP)}
            env["PATH" if F.WIN else "LD_LIBRARY_PATH"] = os.pathsep.join([bins[k], os.environ.get("PATH" if F.WIN else "LD_LIBRARY_PATH", "")])
            arms.append({"name": name, "cmd": [os.path.join(bins[k], "llama-server" + F.EXE), "-m", main_f, "--host", "127.0.0.1", "--port", str(port)]
                         + S[k]["argv"], "port": port, "ready_s": cfg["ready_s"], "extra_body": F.EX, "env": env, "files": files})
            log(m, name, " ".join(arms[-1]["cmd"]))
        if m == aa_m:   # r13c #723 / #489: extra arms on the A/A model, NAME:cand|base:FLAG[,FLAG] (e.g. --mlock), same env as that side
            for spec in (cfg.get("extra_arms") or "").split():
                nm, sd, fl = spec.split(":", 2)
                src = next(x for x in arms if x["name"] == ("U_st" if sd == "cand" else "R10_st"))
                arms.append(dict(src, name=nm, cmd=src["cmd"] + fl.split(","), env=dict(src["env"])))
                log(m, nm, " ".join(arms[-1]["cmd"]))
        groups.append({"name": m, "arms": arms})
    plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": cfg["rounds"], "groups": groups, "scens": cfg["scens"],
            "mem": "none" if (F.WIN or F.DRY) else "amdgpu", "idle_mib": 10 ** 9}
    pp = os.path.join(O, "plan.json"); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
    json.dump(st, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    e = dict(os.environ, QB_NDEC="192", QB_REQ_TIMEOUT=str(cfg["req_timeout_s"]), QB_LAUNCH_WALL=str(cfg["launch_wall_s"]))
    if F.DRY:  # a shared dev host runs other llama-servers: skip the foreign-server guard in a dry run only
        cmd = [sys.executable, "-X", "utf8", "-u", "-c", "import sys; sys.path.insert(0, %r); import h8bench as H; "
               "H.other_servers = lambda own=None: []; H.run(%r, %r)" % (HERE, pp, os.path.join(O, "bench"))]
    else:
        cmd = [sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")]
    if os.environ.get("WARM", "1") == "1" and not F.DRY:   # untimed warm round: the first launch of a model on a host ran 4-8x slower
        wp = dict(plan, rounds=1, scens=["pp8k"], groups=[dict(g, arms=[x for x in g["arms"] if not x["name"].endswith("_aa")]) for g in groups])
        wpp = os.path.join(O, "plan_warm.json"); json.dump(wp, open(wpp, "w", encoding="utf-8"), indent=1)
        log("warm rc", subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", wpp, os.path.join(O, "warm")], env=e))
    rc = subprocess.call(cmd, env=e)
    log("h8bench rc", rc)
    # ---- spec-off multi-turn text on the primary model: the cand's Studio argv minus every speculative flag, same argv + env on cand /
    # base / cand A/A, 1 round, d0 + 3-turn chat (the W6800 HIP Gemma drift showed only on chat turns 2-3; judged per turn)
    so_g = [g for g in groups if g["name"] == aa_m]
    if SPECOFF and so_g:
        S = caps[aa_m]
        a0 = {x["name"]: x for x in so_g[0]["arms"]}
        so_arms = []
        for name, src in (("U_so", "U_st"), ("R10_so", "R10_st"), ("U_so_aa", "U_st")):
            x = dict(a0[src], name=name)
            env = {kk: v for kk, v in S["cand"]["env"].items() if kk.startswith(ENVKEEP)}
            env["PATH" if F.WIN else "LD_LIBRARY_PATH"] = a0[src]["env"]["PATH" if F.WIN else "LD_LIBRARY_PATH"]
            x["env"] = env
            x["cmd"] = a0[src]["cmd"][:7] + nospec(S["cand"]["argv"])
            so_arms.append(x)
        sp = dict(plan, rounds=int(os.environ.get("GATE_SPECOFF_ROUNDS", "1")), scens=["d0", "chat"], groups=[{"name": aa_m, "arms": so_arms}])
        spp = os.path.join(O, "plan_specoff.json"); json.dump(sp, open(spp, "w", encoding="utf-8"), indent=1)
        if F.DRY:
            scmd = [sys.executable, "-X", "utf8", "-u", "-c", "import sys; sys.path.insert(0, %r); import h8bench as H; "
                    "H.other_servers = lambda own=None: []; H.run(%r, %r)" % (HERE, spp, os.path.join(O, "specoff"))]
        else:
            scmd = [sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", spp, os.path.join(O, "specoff")]
        log("specoff rc", subprocess.call(scmd, env=e))
    for g in groups:
        d = os.path.join(O, "bench", g["name"])
        if os.path.exists(os.path.join(d, "rows.jsonl")):
            r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, "R10_st"], capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            open(os.path.join(O, "summ_%s.md" % g["name"]), "w", encoding="utf-8").write(r.stdout + r.stderr); log(g["name"], "\n" + r.stdout)
    done(rc)


if __name__ == "__main__":
    main()
