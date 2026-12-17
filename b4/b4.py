#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""b4.py (machine bundle 4, 12-17): AMD CI gfx1151 driver for rows 13b (o1 r53 qsa-pool-reserve-unshared + RADV_PERFTEST=cswave32
probe), 13c (o1 r58 apu-ubatch-ladder) and 30 (#619 Vulkan iGPU CPU weights in Vulkan_Host). Stdlib only, no token.

Bins (built in this run's build job, GPU masked): round-13 candidate tree + GGML_OP_COUNT 103 bump + 53 llama patch (env switch,
default off). Linux: HIP build overlaid on the r13b release HIP bundle (ROCm runtime from the release), Vulkan build. Windows: Vulkan.
Studio: unsloth main 63615e50 + o1 r53 + o1 r58 Studio patches (b4_studio.patch), plan-only capture (studio_argv_real.py) with the
built binary, plus a capture from unpatched main (byte-identity check). Timing: h8bench.py (rotated arms, fresh server per launch,
A/A arm, greedy), groups run in priority order under a wall-clock budget.

  python -u b4.py --work W --os linux|windows --art-hip PATH --art-vk PATH [--rounds 3] [--budget-min 125]
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import f3amd as F  # noqa: E402

WIN = os.name == "nt"; EXE = ".exe" if WIN else ""
STUDIO_SHA = "63615e501819f73b9ceec4e8eca0ba07173c0290"
SW_B = "LLAMA_QSA_POOL_RESERVE_UNSHARED"; SW_C = "UNSLOTH_RESIDENT_UBATCH_VK_UMA"
REL_HIP = ("app-b13171-mix-e627525-linux-x64-rocm-gfx1151.tar.gz", "487f909b210a2c00574fcb9e1a4c593d0d7d6840d4b469ef5b36822835005d18")
WIKI = ("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11")
SCENS = ["pp512", "pp8k", "d0", "d16k", "chat"]
T0 = time.time()
log = F.log


def left(budget):
    return budget * 60 - (time.time() - T0)


def join_parts(W):
    n, sha = REL_HIP
    dst = os.path.join(W, "dl", n); os.makedirs(os.path.dirname(dst), exist_ok=True)
    parts = sorted(glob.glob(os.path.join(HERE, "assets", n + ".part*")))
    h = hashlib.sha256()
    with open(dst, "wb") as o:
        for p in parts:
            b = open(p, "rb").read(); o.write(b); h.update(b)
    if h.hexdigest() != sha:
        raise SystemExit("release HIP bundle sha mismatch %s" % h.hexdigest())
    log("release HIP bundle re-joined from %d parts, sha ok" % len(parts))
    return dst


def overlay(W, O, reldir, art, name):
    d = os.path.join(W, "bins", name); shutil.rmtree(d, ignore_errors=True); shutil.copytree(reldir, d, symlinks=True)
    t = tarfile.open(art); rep, new = [], []
    for mb in t.getmembers():
        n = mb.name[2:] if mb.name.startswith("./") else mb.name
        if not n or mb.isdir():
            continue
        dst = os.path.join(d, n); (rep if os.path.lexists(dst) else new).append(n)
        if os.path.lexists(dst):
            os.remove(dst)
    t.extractall(d)
    ours = re.compile(r"^(lib)?(llama|ggml|mtmd)", re.I)
    kept = sorted(f for f in os.listdir(d) if ours.match(f) and f not in rep and f not in new and ".so" in f)
    txt = "replaced %d: %s\nnew %d: %s\nkept from release (own libs the build did not make): %s\n" % (len(rep), " ".join(rep), len(new), " ".join(new), " ".join(kept))
    open(os.path.join(O, "overlay_%s.txt" % name), "w", encoding="utf-8").write(txt); log("overlay", name, "\n" + txt)
    return d


def unpack_art(W, art, name):
    d = os.path.join(W, "bins", name); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    if os.path.isdir(art):
        for f in os.listdir(art):
            shutil.copy2(os.path.join(art, f), os.path.join(d, f))
    elif art.endswith(".zip"):
        zipfile.ZipFile(art).extractall(d)
    else:
        tarfile.open(art).extractall(d)
    hit = [r for r, _, fs in os.walk(d) if "llama-server" + EXE in fs]
    return hit[0] if hit else d


def capture(cap_py, studio_be, binp, model, label, O, envs=(), ctx="0"):
    j = os.path.join(O, "sargv", label + ".json"); os.makedirs(os.path.dirname(j), exist_ok=True)
    e = F.env_for(os.path.dirname(binp)); e["PYTHONDONTWRITEBYTECODE"] = "1"
    extra = []
    for kv in envs:
        extra += ["--env", kv]
    r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", studio_be, "--fakebin", binp,
                        "--model", model, "--ctx", ctx, "--spec", "auto", "--label", label, "--out-json", j] + extra,
                       capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
    open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
    shl = os.path.join(os.path.dirname(j), "studio_home", label, "studio.log")
    keyl = []
    if os.path.exists(shl):
        keyl = [x[-400:] for x in open(shl, encoding="utf-8", errors="replace") if re.search(r"Qwen4 on GPU|ubatch|QSA|resident|stepping|APU|Vulkan KQ", x)]
    rj = json.load(open(j, encoding="utf-8")) if os.path.exists(j) else {}
    av = rj.get("argv") or []
    ub = av[av.index("--ubatch-size") + 1] if "--ubatch-size" in av else None
    c = av[av.index("-c") + 1] if "-c" in av else (av[av.index("--ctx-size") + 1] if "--ctx-size" in av else None)
    res = {"rc": r.returncode, "ubatch": ub, "ctx": c, "argv": av, "env_added": rj.get("env_added") or {}, "studio_lines": keyl[-12:],
           "tail": (r.stdout + r.stderr)[-1500:] if not av else ""}
    log("capture", label, "rc", r.returncode, "ub", ub, "ctx", c, json.dumps(keyl[-6:])[:2000])
    return res


def senv_of(cap):
    return {k: v for k, v in (cap.get("env_added") or {}).items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_", "RADV_"))}


def set_ub(argv, ub):
    a = list(argv)
    if "--ubatch-size" in a:
        a[a.index("--ubatch-size") + 1] = str(ub)
    else:
        a += ["--ubatch-size", str(ub)]
    if "--batch-size" in a and int(a[a.index("--batch-size") + 1]) < ub:
        a[a.index("--batch-size") + 1] = str(ub)
    return a


def mk_arm(name, b, argv, model, files, env_extra=None):
    env = {("PATH" if WIN else "LD_LIBRARY_PATH"): os.pathsep.join([b, os.environ.get("PATH" if WIN else "LD_LIBRARY_PATH", "")])}
    env.update(env_extra or {})
    argv = list(argv)
    if "--verbosity" not in argv and "-lv" not in argv:  # INFO lines (compute buffer, n_ubatch, engagement) need verbosity 4
        argv += ["-lv", "4"]
    return {"name": name, "cmd": [os.path.join(b, "llama-server" + EXE), "-m", model, "--host", "127.0.0.1", "--port", str(F.PORT)] + list(argv),
            "port": F.PORT, "ready_s": 1500, "extra_body": F.EX, "env": env, "files": files}


def run_group(O, name, arms, rounds, scens, budget, per_launch_s):
    need = len(arms) * rounds * per_launch_s
    if left(budget) < need:
        r2 = int(left(budget) // max(1, len(arms) * per_launch_s))
        if r2 < min(rounds, 2) and not (rounds == 1 and r2 >= 1):
            log("SKIP group", name, "need %.0f s, left %.0f s" % (need, left(budget))); return {"skipped": True, "need_s": need}
        log("group", name, "rounds cut %d -> %d (budget)" % (rounds, r2)); rounds = r2
    plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": rounds, "groups": [{"name": name, "arms": arms}], "scens": scens,
            "mem": "none" if WIN else "amdgpu", "idle_mib": 10 ** 9}
    pp = os.path.join(O, "plan_%s.json" % name); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
    for a in arms:
        log(name, a["name"], " ".join(a["cmd"][7:]), json.dumps({k: v for k, v in a["env"].items() if k not in ("PATH", "LD_LIBRARY_PATH")}))
    e = dict(os.environ); e["QB_NDEC"] = "192"; t = time.time()
    rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")], env=e)
    dt = time.time() - t
    log("group", name, "rc", rc, "in %.0f s (%.0f s per launch)" % (dt, dt / max(1, len(arms) * rounds)))
    return {"rc": rc, "rounds": rounds, "s": round(dt), "per_launch_s": dt / max(1, len(arms) * rounds)}


def kld(O, b, model, ubs, budget, tag):
    """llama-perplexity KLD: base ub512, then each ub vs that base (same binary, same kernels; prefill rounding only)."""
    res = {}
    if left(budget) < 60 * (2 + len(ubs)):
        return {"skipped": True}
    wiki = os.path.join(O, "..", "wiki", "wikitext-2-raw", "wiki.test.raw")
    base = os.path.join(O, "..", "kld_base_%s.bin" % tag)
    env = F.env_for(b)
    common = [os.path.join(b, "llama-perplexity" + EXE), "-m", model, "-f", wiki, "-ngl", "99", "-fa", "on", "-c", "4096", "-b", "4096", "--chunks", "4"]
    for ub in [512] + list(ubs):
        lg = os.path.join(O, "kld_%s_ub%d.log" % (tag, ub))
        args = common + ["-ub", str(ub), "--kl-divergence-base", base] + (["--kl-divergence"] if ub != 512 else [])
        t = time.time()
        r = subprocess.run(args, capture_output=True, text=True, env=env, timeout=1500, encoding="utf-8", errors="replace")
        open(lg, "w", encoding="utf-8").write(r.stdout + r.stderr)
        txt = r.stdout + r.stderr
        g = lambda p: (re.findall(p, txt) or [None])[-1]  # noqa: E731
        res[ub] = {"rc": r.returncode, "s": round(time.time() - t), "ppl": g(r"Final estimate: PPL = ([\d.]+)") or g(r"Mean PPL\(Q\)\s*:\s*([\d.]+)"),
                   "mean_kld": g(r"Mean\s+KLD:\s+([-\d.]+)"), "same_top": g(r"Same top p:\s+([\d.]+)"),
                   "cb": re.findall(r"(\w+) compute buffer size =\s+([\d.]+) MiB", txt)[:4]}
        log("kld", tag, ub, json.dumps(res[ub]))
        if r.returncode != 0 and ub == 512:
            break
    try:
        os.remove(base)
    except Exception:
        pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--os", required=True)
    ap.add_argument("--art-hip", default=""); ap.add_argument("--art-vk", default="")
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--budget-min", type=float, default=125)
    ap.add_argument("--mode", default="full", help="full | lvk (Linux release Vulkan: cswave32 + #619 only) | st619 (row 30 on Studio's own argv only: auto vs --cpu-host-buffer on)")
    a = ap.parse_args()
    F.load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    st = {"os": a.os, "notes": [], "groups": {}}
    sp = os.path.join(O, "b4_status.json")
    save = lambda: json.dump(st, open(sp, "w", encoding="utf-8"), indent=1)  # noqa: E731
    mj, links = F.model_jobs(W, ["q4q4"], False)
    with cf.ThreadPoolExecutor(8) as ex:
        fs = [ex.submit(F.fetch, *j) for j in mj] + [ex.submit(F.fetch, WIKI[0], os.path.join(W, "dl", "wikitext-2-raw-v1.zip"), WIKI[1])]
        cap = ex.submit(F.capture_python, W, O)
        for f in fs:
            try:
                log(f.result())
            except Exception as e:
                log("FETCH FAILED", e); st["notes"].append("fetch failed: %s" % e)
        cap_py, cap_gpu = cap.result()
    for s_, d in links:
        os.makedirs(os.path.dirname(d), exist_ok=True); F.link(s_, d)
    zipfile.ZipFile(os.path.join(W, "dl", "wikitext-2-raw-v1.zip")).extractall(os.path.join(W, "wiki"))
    md = os.path.join(W, "m", "q4q4"); M = os.path.join(md, os.path.basename(F.MODELS["q4q4"][0][2]))
    files = [M, os.path.join(md, F.MODELS["q4q4"][1][1])]
    st["torch_gpu"] = cap_gpu; log("setup done in %.0f s" % (time.time() - T0))
    # ---- bins
    bins = {}
    try:
        if a.os == "linux":
            if a.art_hip and os.path.exists(a.art_hip):
                rel = F.unpack(join_parts(W), os.path.join(W, "bins", "rel_hip"))
                bins["hip"] = overlay(W, O, rel, a.art_hip, "hip")
            else:
                st["notes"].append("HIP build artifact missing: %r" % a.art_hip)
        if a.art_vk and os.path.exists(a.art_vk):
            bins["vk"] = unpack_art(W, a.art_vk, "vk")
        else:
            st["notes"].append("Vulkan build artifact missing: %r" % a.art_vk)
    except Exception as e:
        st["notes"].append("bins: %s" % e); log("bins failed", e)
    for k in list(bins):
        out = F.probe(k, bins[k], O)
        if not F.has_gpu(out, vk=(k == "vk")):
            st["notes"].append("%s lists no GPU device: dropped" % k); bins.pop(k)
    st["bins"] = sorted(bins); save()
    if not bins:
        log("no usable bins"); save(); print("=== B4 DONE ===", flush=True); return 1
    # ---- Studio captures (plan-only): main (unpatched) and main + r53 + r58
    caps = {}
    try:
        src = os.path.join(W, "unsloth"); srcm = os.path.join(W, "unsloth_main")
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
        subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO_SHA], check=True, timeout=900)
        subprocess.run(["git", "-C", src, "worktree", "add", "-q", "--detach", srcm, STUDIO_SHA], check=True, timeout=900)
        r = subprocess.run(["git", "-C", src, "apply", os.path.join(HERE, "b4_studio.patch")], capture_output=True, text=True)
        st["studio_patch_rc"] = r.returncode; log("studio patch rc", r.returncode, r.stderr[-500:])
        be, bem = os.path.join(src, "studio", "backend"), os.path.join(srcm, "studio", "backend")
        plan = []
        if "hip" in bins:
            hb = os.path.join(bins["hip"], "llama-server")
            plan += [("hip_main", bem, hb, []), ("hip_off", be, hb, []), ("hip_c", be, hb, [SW_C + "=1"]),
                     ("hip_b", be, hb, [SW_B + "=1"]), ("hip_cb", be, hb, [SW_C + "=1", SW_B + "=1"])]
        if "vk" in bins:
            vb = os.path.join(bins["vk"], "llama-server" + EXE)
            if a.mode in ("st619", "lvk"):
                plan += [("vk_off", bem, vb, [])]
            else:
                plan += [("vk_main", bem, vb, []), ("vk_off", be, vb, []), ("vk_c", be, vb, [SW_C + "=1"]), ("vk_b", be, vb, [SW_B + "=1"]),
                         ("vk_cb", be, vb, [SW_C + "=1", SW_B + "=1"])]
        for lab, b_, binp, envs in plan:
            caps[lab] = capture(cap_py, b_, binp, M, lab, O, envs)
    except Exception as e:
        log("studio capture failed", type(e).__name__, e); st["notes"].append("studio capture failed: %s" % e)
    clean = {k: F.clean(v["argv"], md) if v.get("argv") else None for k, v in caps.items()}
    st["captures"] = {k: {x: v[x] for x in ("rc", "ubatch", "ctx", "studio_lines", "tail")} for k, v in caps.items()}
    for fam in ("hip", "vk"):
        if clean.get(fam + "_main") is not None and clean.get(fam + "_off") is not None:
            st["captures"]["%s_main_eq_off" % fam] = clean[fam + "_main"] == clean[fam + "_off"]
        for k in ("c", "b", "cb"):
            if clean.get(fam + "_off") is not None and clean.get("%s_%s" % (fam, k)) is not None:
                x, y = clean[fam + "_off"], clean["%s_%s" % (fam, k)]
                st["captures"]["%s_%s_diff" % (fam, k)] = {"only_off": [v for v in x if v not in y][:20], "only_on": [v for v in y if v not in x][:20]}
    json.dump({k: clean[k] for k in clean}, open(os.path.join(O, "STUDIO_argv.json"), "w", encoding="utf-8"), indent=1)
    save()
    # ---- groups in priority order
    B = a.budget_min; R = a.rounds; per = 170.0
    on_b = {SW_B: "1"}

    def argv_or_forced(fam, k, ub):
        av = clean.get("%s_%s" % (fam, k))
        if av and "--ubatch-size" in av:
            return av, "studio"
        base = clean.get(fam + "_off")
        st["notes"].append("%s_%s: Studio did not emit --ubatch-size; arm forced to ub %d on the off argv" % (fam, k, ub))
        return set_ub(base, ub), "forced"

    if a.os == "linux" and "hip" in bins and clean.get("hip_off"):
        hb = bins["hip"]; off = clean["hip_off"]; se = senv_of(caps["hip_off"])
        c_av, c_src = argv_or_forced("hip", "c", 1024); cb_av, cb_src = argv_or_forced("hip", "cb", 2048)
        st["hip_arm_src"] = {"c1024": c_src, "c2048b": cb_src}
        arms = [mk_arm("off", hb, off, M, files, se), mk_arm("b13", hb, clean.get("hip_b") or off, M, files, dict(se, **on_b)),
                mk_arm("c1024", hb, c_av, M, files, se), mk_arm("c2048b", hb, cb_av, M, files, dict(se, **on_b)), mk_arm("off_aa", hb, off, M, files, se)]
        g = run_group(O, "hip", arms, R, SCENS, B, per); st["groups"]["hip"] = g; save()
        if g.get("per_launch_s"):
            per = max(60.0, g["per_launch_s"] * 1.1)
        st["groups"]["kld_hip"] = kld(O, hb, M, [1024, 2048, 256], B, "hip"); save()
        arms = [mk_arm("off2048", hb, set_ub(off, 2048), M, files, se)]
        st["groups"]["hipprobe"] = run_group(O, "hipprobe", arms, 1, ["pp8k"], B, per); save()
    if "vk" in bins and clean.get("vk_off"):
        # row 30 on Studio's own Vulkan argv (Windows: -ngl -1 --fit off leaves ~11 GB of CPU weights out of Vulkan_Host under #619 AUTO)
        vb = bins["vk"]; voff = clean["vk_off"]; se = senv_of(caps["vk_off"])
        arms = [mk_arm("st_auto", vb, voff, M, files, se), mk_arm("st_hoston", vb, voff + ["--cpu-host-buffer", "on"], M, files, se),
                mk_arm("st_auto_aa", vb, voff, M, files, se)]
        if a.mode == "st619":
            st["groups"]["vkst619"] = run_group(O, "vkst619", arms, R, ["pp512", "pp8k", "d16k", "d0"], B, 90.0); save()
            st["wall_s"] = round(time.time() - T0); save()
            r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "b4summ.py"), O], capture_output=True, text=True, encoding="utf-8", errors="replace")
            open(os.path.join(O, "SUMMARY.md"), "w", encoding="utf-8").write(r.stdout + r.stderr); log("\n" + r.stdout + r.stderr[-3000:])
            print("=== B4 DONE ===", flush=True)
            return 0
        st619_arms = arms
    else:
        st619_arms = None
    if "vk" in bins:
        vb = bins["vk"]
        voff = clean.get("vk_off")
        if a.os == "windows" and voff:
            se = senv_of(caps["vk_off"])
            c_av, c_src = argv_or_forced("vk", "c", 1024); st["vk_arm_src"] = {"c": c_src}
            arms = [mk_arm("off", vb, voff, M, files, se), mk_arm("b13", vb, clean.get("vk_b") or voff, M, files, dict(se, **on_b)),
                    mk_arm("c", vb, c_av, M, files, se), mk_arm("off_aa", vb, voff, M, files, se)]
            g = run_group(O, "vk", arms, R, SCENS, B, per); st["groups"]["vk"] = g; save()
            if g.get("per_launch_s"):
                per = max(60.0, g["per_launch_s"] * 1.1)
            st["groups"]["kld_vk"] = kld(O, vb, M, [1024, 256], B, "vk"); save()
        # row 30: partial spill that fits GTT, AUTO (#619: CPU weights kept out of Vulkan_Host) vs --cpu-host-buffer on
        sp_ = ["-ngl", "99", "-ncmoe", "20", "-c", "16384", "-np", "1", "-fa", "on"]
        arms = [mk_arm("auto", vb, sp_, M, files), mk_arm("hoston", vb, sp_ + ["--cpu-host-buffer", "on"], M, files), mk_arm("auto_aa", vb, sp_, M, files)]
        st["groups"]["vk619"] = run_group(O, "vk619", arms, R, ["pp512", "pp8k", "d0"], B, 120.0); save()
        if a.os == "linux" and voff:
            se = senv_of(caps["vk_off"])
            arms = [mk_arm("off", vb, voff, M, files, se), mk_arm("b13", vb, clean.get("vk_b") or voff, M, files, dict(se, **on_b)),
                    mk_arm("w32", vb, voff, M, files, dict(se, RADV_PERFTEST="cswave32")), mk_arm("off_aa", vb, voff, M, files, se)]
            if a.mode == "lvk":  # release r13b Vulkan asset (no 53 patch): zero-code cswave32 probe only
                arms = [x for x in arms if x["name"] != "b13"]
            st["groups"]["vk"] = run_group(O, "vk", arms, R, SCENS, B, per); save()
        if voff and a.mode == "full":  # 1M x ub2048 with 13b on: does the 4 GiB f16 KQ mask allocate on this Vulkan driver (r53 A.6 / r58 A.2)?
            se = senv_of(caps["vk_off"])
            arms = [mk_arm("b2048", vb, set_ub(voff, 2048), M, files, dict(se, **on_b))]
            st["groups"]["vkprobe"] = run_group(O, "vkprobe", arms, 1, ["pp8k"], B, per); save()
    if st619_arms and a.os == "linux" and a.mode == "full":
        st["groups"]["vkst619"] = run_group(O, "vkst619", st619_arms, R, ["pp512", "pp8k", "d16k", "d0"], B, 90.0); save()
    st["wall_s"] = round(time.time() - T0); save()
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "b4summ.py"), O], capture_output=True, text=True, encoding="utf-8", errors="replace")
    open(os.path.join(O, "SUMMARY.md"), "w", encoding="utf-8").write(r.stdout + r.stderr); log("\n" + r.stdout + r.stderr[-3000:])
    print("=== B4 DONE ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
