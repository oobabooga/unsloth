#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r45.py --work W --os linux|windows: o1 r45 45-resident-ubatch-vk-uma (Studio planner opt-in UNSLOTH_RESIDENT_UBATCH_VK_UMA=1) on gfx1151.
Published b13171-mix-b01aa90 Vulkan asset (U_r10v) in every arm; Studio = unsloth c71c912fbd + the r45 patch (plan-only capture).
 0 engagement: Studio Vulkan argv for Qwen4 UD-Q4_K_XL, switch unset vs =1 (argv diff must be exactly --ubatch-size 2048, log 'admitted by').
   Not engaged -> stop.
 1 llama-bench -ub 512,1024,2048 -p 8192 (+ -ub 512,2048 -p 2048 -n 32 -d 16384)
 2 server off / on / aa (captured argv, on = the switch-on argv), 3 rotated rounds, pp8k d0 d16k chat, peak device memory (amdgpu sysfs)
 3 KLD: perplexity -c 4096 -b 4096 --chunks 8 wikitext-2 test, base ub 512, ub 2048 and control ub 256 vs that base; r37 rule
   (KLD <= control, same-top >= control, |PPL delta| <= control's), REVIEW between 1x and 1.5x control KLD."""
import argparse, json, os, re, subprocess, sys, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import f3amd as F  # noqa: E402

STUDIO_SHA = "c71c912fbd3376cedfe30a4599fa91d7f190bfd4"
WIKI = ("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11")
SW = "UNSLOTH_RESIDENT_UBATCH_VK_UMA"


def run(cmd, out, env=None, timeout=3600):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout, encoding="utf-8", errors="replace")
    open(out, "w", encoding="utf-8").write("$ %s\nrc %s (%.0f s)\n%s\n%s" % (" ".join(cmd), r.returncode, time.time() - t0, r.stdout, r.stderr))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--os", required=True); a = ap.parse_args()
    F.load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    V = {"verdict": {}, "notes": []}
    u, s = F.ASSETS[a.os]["r10v"]
    jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s), (WIKI[0], os.path.join(W, "dl", "wikitext-2-raw-v1.zip"), WIKI[1])]
    mj, links = F.model_jobs(W, ["q4q4"], False)
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(6) as ex:
        fs = [ex.submit(F.fetch, *j) for j in jobs + mj]; cap = ex.submit(F.capture_python, W, O)
        for f in fs:
            F.log(f.result())
        cap_py, cap_gpu = cap.result()
    for s_, d in links:
        os.makedirs(os.path.dirname(d), exist_ok=True); F.link(s_, d)
    B = F.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", "r10v"))
    pv = F.probe("r10v", B, O)
    if not F.has_gpu(pv, vk=True):
        V["notes"].append("HARNESS: r10v lists no Vulkan0"); json.dump(V, open(os.path.join(O, "r45.json"), "w"), indent=1); sys.exit(3)
    zipfile.ZipFile(os.path.join(W, "dl", "wikitext-2-raw-v1.zip")).extractall(os.path.join(W, "wiki"))
    wiki = os.path.join(W, "wiki", "wikitext-2-raw", "wiki.test.raw")
    md = os.path.join(W, "m", "q4q4"); M = os.path.join(md, os.path.basename(F.MODELS["q4q4"][0][2]))
    files = [M] + [os.path.join(md, f[1]) for f in F.MODELS["q4q4"] if f[0] == "S2"]
    # ---- Studio c71c912fbd + r45 patch
    src = os.path.join(W, "unsloth")
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
    subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO_SHA], check=True, timeout=900)
    ap_ = subprocess.run(["git", "-C", src, "apply", "--whitespace=nowarn", os.path.join(HERE, "r45.patch")], capture_output=True, text=True)
    F.log("studio", STUDIO_SHA, "patch rc", ap_.returncode, ap_.stderr[-500:]); V["studio"] = STUDIO_SHA; V["patch_rc"] = ap_.returncode
    if ap_.returncode:
        V["notes"].append("HARNESS: patch does not apply"); json.dump(V, open(os.path.join(O, "r45.json"), "w"), indent=1); sys.exit(3)
    V["torch_gpu"] = cap_gpu
    # ---- step 0: capture off / on
    caps = {}
    for t, extra in (("off", []), ("on", ["--env", SW + "=1"])):
        j = os.path.join(O, "sargv", "q4q4_%s.json" % t); os.makedirs(os.path.dirname(j), exist_ok=True)
        e = F.env_for(B); e["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                            "--fakebin", os.path.join(B, "llama-server" + F.EXE), "--model", M, "--ctx", "0", "--spec", "auto",
                            "--label", "q4q4_" + t, "--out-json", j] + extra, capture_output=True, text=True, env=e, timeout=900,
                           encoding="utf-8", errors="replace")
        open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
        slog = os.path.join(os.path.dirname(j), "studio_home", "q4q4_" + t, "studio.log")
        st = open(slog, encoding="utf-8", errors="replace").read() if os.path.exists(slog) else ""
        lines = [x for x in st.splitlines() if re.search(r"ubatch|admitted by|micro-batch", x)]
        F.log("capture", t, "rc", r.returncode, "\n  " + "\n  ".join(lines[-8:]))
        if r.returncode == 0 and os.path.exists(j):
            rj = json.load(open(j, encoding="utf-8"))
            caps[t] = {"argv": F.clean(rj.get("argv") or ["x"], md), "env": rj.get("env_added") or {}, "lines": lines}
    if set(caps) != {"off", "on"} or not caps["off"]["argv"]:
        V["notes"].append("HARNESS: Studio capture failed"); json.dump(V, open(os.path.join(O, "r45.json"), "w"), indent=1); sys.exit(3)
    off, on = caps["off"]["argv"], caps["on"]["argv"]
    import difflib
    diff = [d for d in difflib.ndiff(off, on) if d[:1] in "+-"]
    admitted = any("admitted by" in x for x in caps["on"]["lines"])
    engaged = admitted and "--ubatch-size" in on and on[on.index("--ubatch-size") + 1] == "2048" and \
        [x for i, x in enumerate(on) if not (x == "--ubatch-size" or (i and on[i - 1] == "--ubatch-size"))] == off
    V["step0"] = {"diff": diff, "admitted_line": admitted, "engaged": engaged, "off_lines": caps["off"]["lines"][-6:], "on_lines": caps["on"]["lines"][-6:],
                  "off_argv": off, "on_argv": on}
    F.log("STEP0 engaged", engaged, "diff", diff)
    json.dump(V, open(os.path.join(O, "r45.json"), "w"), indent=1)
    if not engaged:
        V["verdict"]["step0"] = "NOT ENGAGED: Studio keeps 512 (see on_lines for the 'would need X of Y MiB' line); stop"; json.dump(V, open(os.path.join(O, "r45.json"), "w"), indent=1)
        print("=== R45 DONE (not engaged) ===", flush=True); return
    env = F.env_for(B)
    # ---- step 1
    lb = os.path.join(B, "llama-bench" + F.EXE)
    run([lb, "-m", M, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512,1024,2048", "-p", "8192", "-n", "0", "-r", "3", "-o", "md"], os.path.join(O, "bench_pp8k.md"), env)
    run([lb, "-m", M, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512,2048", "-p", "2048", "-n", "32", "-d", "16384", "-r", "3", "-o", "md"], os.path.join(O, "bench_d16k.md"), env)
    F.log("step1\n" + open(os.path.join(O, "bench_pp8k.md"), encoding="utf-8").read()[-1500:] + open(os.path.join(O, "bench_d16k.md"), encoding="utf-8").read()[-1200:])
    # ---- step 2
    senv = {k: v for k, v in caps["off"]["env"].items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_"))}
    arms = []
    for name, av in (("off", off), ("on", on), ("aa", off)):
        e = dict(senv)
        if F.WIN:
            e["PATH"] = os.pathsep.join([B, os.environ.get("PATH", "")])
        else:
            e["LD_LIBRARY_PATH"] = os.pathsep.join([B, os.environ.get("LD_LIBRARY_PATH", "")])
        arms.append({"name": name, "cmd": [os.path.join(B, "llama-server" + F.EXE), "-m", M, "--host", "127.0.0.1", "--port", str(F.PORT)] + av,
                     "port": F.PORT, "ready_s": 1200, "extra_body": F.EX, "env": e, "files": files})
    plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": 3, "groups": [{"name": "q4q4", "arms": arms}],
            "scens": ["pp8k", "d0", "d16k", "chat"], "mem": "none" if F.WIN else "amdgpu", "idle_mib": 10 ** 9}
    pp = os.path.join(O, "plan.json"); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
    e2 = dict(os.environ); e2["QB_NDEC"] = "192"
    rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")], env=e2)
    F.log("h8bench rc", rc)
    # ---- step 3
    lp = os.path.join(B, "llama-perplexity" + F.EXE); kb = os.path.join(W, "base512.kld")
    PA = ["-m", M, "-f", wiki, "-ngl", "99", "-fa", "on", "-c", "4096", "-b", "4096", "--chunks", "8"]
    run([lp] + PA + ["-ub", "512", "--kl-divergence-base", kb], os.path.join(O, "ppl512.log"), env, 5400)
    for ub in ("2048", "256"):
        run([lp] + PA + ["-ub", ub, "--kl-divergence-base", kb, "--kl-divergence"], os.path.join(O, "kld%s.log" % ub), env, 5400)
    try:
        os.remove(kb)
    except OSError:
        pass

    def g(f, pat):
        m = re.search(pat, open(os.path.join(O, f), encoding="utf-8", errors="replace").read()); return float(m.group(1)) if m else None
    k = {ub: dict(kld=g("kld%s.log" % ub, r"Mean\s+KLD:\s+(-?[0-9.e+-]+)"), top=g("kld%s.log" % ub, r"Same top p:\s+([0-9.]+)"),
                  ppl=g("kld%s.log" % ub, r"Mean PPL\(Q\)\s*:\s*([0-9.]+)")) for ub in ("2048", "256")}
    k["base_ppl"] = g("ppl512.log", r"Final estimate: PPL = ([0-9.]+)")
    V["step3"] = k
    try:
        b, w, c = k["base_ppl"], k["2048"], k["256"]
        dw, dc = abs(w["ppl"] / b - 1), abs(c["ppl"] / b - 1)
        k["ppl_delta_2048_pct"], k["ppl_delta_256_pct"] = round(100 * (w["ppl"] / b - 1), 3), round(100 * (c["ppl"] / b - 1), 3)
        k["high_ppl_regime"] = b > 10
        # r37 rule: KLD(2048) <= KLD(256 control), same-top >= control, |PPL delta| <= control's; 1x-1.5x control = REVIEW, never a pass
        if w["kld"] <= c["kld"] and w["top"] >= c["top"] and dw <= dc:
            V["verdict"]["kld"] = "PASS"
        elif w["kld"] <= 1.5 * c["kld"]:
            V["verdict"]["kld"] = "REVIEW"
        else:
            V["verdict"]["kld"] = "FAIL"
    except Exception as ex_:
        V["verdict"]["kld"] = "VOID %s" % ex_
    json.dump(V, open(os.path.join(O, "r45.json"), "w"), indent=1)
    F.log("R45", json.dumps(V)[:3000])
    print("=== R45 DONE ===", flush=True)


if __name__ == "__main__":
    main()
