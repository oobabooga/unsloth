#!/usr/bin/env python3
"""p14amd.py: phase 2 on one gfx1151 runner (Linux ROCm or Windows HIP), a port of kitp14/p14pod.sh. Stdlib only, no token.
One binary: p14-both b82e19b9 (round-11 tree 9c5f27b4 + GGML_HIP_FA_KV_ROWS + GGML_CUDA_FA_MMA_BIAS_INDEXED ports, default off), built in this
run's build job, overlaid on the round-10 release bundle. Per switch: test-backend-ops -o FLASH_ATTN_EXT (none / each =1), KLD (switch 0 base vs 1,
llama-perplexity), qbench arms P0 / P1 / P0_aa (switch 0 / 1 / 0) rotated, fresh server per launch, greedy text identity.

  python -u p14amd.py --work DIR --os linux|windows --art PATH [--rounds 3]
"""
import argparse, collections, glob, json, os, shutil, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import f3amd as F  # noqa: E402  (fetch, unpack, overlay_r11, model table)

WIN = os.name == "nt"; EXE = ".exe" if WIN else ""
SW = {"kvrows": "GGML_HIP_FA_KV_ROWS", "bias": "GGML_CUDA_FA_MMA_BIAS_INDEXED"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def env_with(B, extra=None):
    e = dict(os.environ)
    if WIN:
        e["PATH"] = B + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = B + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    for k in SW.values():
        e.pop(k, None)
    e.update(extra or {})
    return e


def run(cmd, out, env, timeout):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, stdout=open(out, "w", encoding="utf-8"), stderr=subprocess.STDOUT, env=env, timeout=timeout)
        rc = r.returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
    return rc, time.time() - t0


def grep(path, *keys):
    try:
        return [ln.rstrip() for ln in open(path, encoding="utf-8", errors="replace") if any(k in ln for k in keys)]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--os", required=True); ap.add_argument("--art", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--dry", default="")
    ap.add_argument("--skip", default="")  # comma list of tbo,kld
    a = ap.parse_args()
    F.DRY = a.dry or None
    F.load_shas()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    res = {"os": a.os, "notes": []}
    u, s = F.ASSETS[a.os]["r10"]
    jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s)]
    mj, links = F.model_jobs(W, ["q4q4", "ink"], False)
    mj = [j for j in mj if "dflash" not in j[1] and "dspark" not in j[1]]
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(6) as ex:
        for f in [ex.submit(F.fetch, *j) for j in jobs + mj]:
            log(f.result())
    for s_, d in links:
        if os.path.exists(s_):
            os.makedirs(os.path.dirname(d), exist_ok=True); F.link(s_, d)
    r10 = F.unpack(jobs[0][1], os.path.join(W, "bins", "r10"))
    B = F.overlay_r11(W, O, r10, a.art)
    shutil.move(os.path.join(O, "r11_overlay.txt"), os.path.join(O, "p14_overlay.txt"))
    for args in (["--version"], ["--list-devices"]):
        r = subprocess.run([os.path.join(B, "llama-server" + EXE)] + args, capture_output=True, text=True, env=env_with(B), timeout=300,
                           encoding="utf-8", errors="replace")
        log("$ llama-server", *args, "\n" + (r.stdout + r.stderr)[-1500:]); res["server_" + args[0][2:]] = (r.stdout + r.stderr)[-600:]
    Q4 = os.path.join(W, "m", "q4q4", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf")
    INK = os.path.join(W, "m", "ink", "Inkling-2-Mini-UD-Q4_K_XL.gguf")
    # 1. test-backend-ops FLASH_ATTN_EXT: no switch, each switch on
    tbo = os.path.join(B, "test-backend-ops" + EXE)
    res["tbo"] = {}
    for sw in ([] if "tbo" in a.skip else ["none"] + list(SW.values())):
        p = os.path.join(O, "tbo_%s.txt" % sw)
        if not os.path.exists(tbo):
            res["tbo"][sw] = "test-backend-ops missing from the build"; continue
        rc, dt = run([tbo, "-o", "FLASH_ATTN_EXT", "-b", "ROCm0"], p, env_with(B, {} if sw == "none" else {sw: "1"}), 2400)
        summ = [x for x in grep(p, "tests passed", "Backend ROCm0") if x][-2:]
        res["tbo"][sw] = {"rc": rc, "s": round(dt), "summary": summ, "fail_lines": len(grep(p, "FAIL")), "engaged": len(grep(p, "engaged"))}
        log("tbo", sw, res["tbo"][sw])
    # 2. KLD: base logits with the switch off, then the switch on vs base
    ppl = os.path.join(B, "llama-perplexity" + EXE)
    kt = os.path.join(HERE, "kld.txt")
    res["kld"] = {}
    for t, m, c in (() if "kld" in a.skip else (("kvrows", Q4, 32768), ("bias", INK, 8192))):
        if not os.path.exists(ppl):
            res["kld"][t] = "llama-perplexity missing"; continue
        bb = os.path.join(W, "kld_%s.bin" % t)
        base = [ppl, "-m", m, "-f", kt, "-c", str(c), "-b", "2048", "-ub", "512", "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
                "--chunks", "4", "-lv", "4", "--kl-divergence-base", bb]
        rc0, _ = run(base, os.path.join(O, "kld_%s_base.txt" % t), env_with(B), 3600)
        rc1, _ = run(base + ["--kl-divergence"], os.path.join(O, "kld_%s_on.txt" % t), env_with(B, {SW[t]: "1"}), 3600)
        rca, _ = run(base + ["--kl-divergence"], os.path.join(O, "kld_%s_aa.txt" % t), env_with(B), 3600)  # A/A: switch off vs base
        res["kld"][t] = {"rc": [rc0, rc1], "engaged_base": len(grep(os.path.join(O, "kld_%s_base.txt" % t), "engaged")),
                         "engaged_on": len(grep(os.path.join(O, "kld_%s_on.txt" % t), "engaged")),
                         "engage_line": (grep(os.path.join(O, "kld_%s_on.txt" % t), "engaged") or [""])[0][:300],
                         "stats": grep(os.path.join(O, "kld_%s_on.txt" % t), "Mean    KLD", "Mean KLD", "Same top p", "Mean PPL", "Maximum KLD", "99.0%   KLD"),
                         "rc_aa": rca, "engaged_aa": len(grep(os.path.join(O, "kld_%s_aa.txt" % t), "engaged")),
                         "stats_aa": grep(os.path.join(O, "kld_%s_aa.txt" % t), "Mean    KLD", "Mean KLD", "Same top p", "Mean PPL(Q)/", "Maximum KLD", "99.0%   KLD")}
        log("kld", t, res["kld"][t])
        try:
            os.remove(bb)
        except Exception:
            pass
    # 3. timing + greedy text identity: P0 / P1 / P0_aa, rotated, fresh server per launch (h8bench launcher, kitp14 qbench with d32k)
    res["timing"] = {}
    for t, m, args, scens in (("kvrows", Q4, ["-c", "40960"], ["d16k", "d32k"]), ("bias", INK, ["-c", "16384"], ["pp512", "pp8k", "d0"])):
        arms = []
        files = [m] + ([m.replace("00001-of", "00002-of")] if "00001-of" in m else [])
        for nm, v in (("P0", "0"), ("P1", "1"), ("P0_aa", "0")):
            e = {SW[t]: v}
            if WIN:
                e["PATH"] = B + os.pathsep + os.environ.get("PATH", "")
            else:
                e["LD_LIBRARY_PATH"] = B + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")
            arms.append({"name": nm, "cmd": [os.path.join(B, "llama-server" + EXE), "-m", m, "--host", "127.0.0.1", "--port", str(F.PORT)] + args +
                         ["-np", "1", "-fa", "on", "-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "-lm", "none", "-lv", "4"],
                         "port": F.PORT, "ready_s": 1800, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, "env": e, "files": files})
        plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": a.rounds, "groups": [{"name": "t_" + t, "arms": arms}], "scens": scens,
                "mem": "none" if WIN else "amdgpu", "idle_mib": 10 ** 9}
        pp = os.path.join(O, "plan_%s.json" % t); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
        rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, O])
        d = os.path.join(O, "t_" + t)
        r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, "P0"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        open(os.path.join(O, "t_%s.md" % t), "w", encoding="utf-8").write(r.stdout + r.stderr); log(t, "\n" + r.stdout)
        rows = [json.loads(ln) for ln in open(os.path.join(d, "rows.jsonl"), encoding="utf-8") if '"status": "ok"' in ln] if os.path.exists(os.path.join(d, "rows.jsonl")) else []
        by = collections.defaultdict(dict)
        for x in rows:
            by[(x["round"], x["scen"], x.get("turn", 0))][x["arm"]] = x["sha"]
        pairs = lambda p, q: (sum(1 for v in by.values() if v.get(p) and v.get(q) and v[p] == v[q]), sum(1 for v in by.values() if v.get(p) and v.get(q)))  # noqa: E731
        eng = {nm: sum(1 for f in glob.glob(os.path.join(d, "srv_%s_r*.log" % nm)) if grep(f, "engaged")) for nm in ("P0", "P1", "P0_aa")}
        res["timing"][t] = {"rc": rc, "P0==P1": pairs("P0", "P1"), "P0==P0_aa": pairs("P0", "P0_aa"), "P1==P0_aa": pairs("P1", "P0_aa"),
                            "engaged_server_logs": eng, "non_ok": sum(1 for ln in open(os.path.join(d, "rows.jsonl"), encoding="utf-8") if '"status": "ok"' not in ln and '"status": "peak"' not in ln) if os.path.exists(os.path.join(d, "rows.jsonl")) else None}
        log("timing", t, res["timing"][t])
    json.dump(res, open(os.path.join(O, "p14_result.json"), "w", encoding="utf-8"), indent=1)
    print("=== P14AMD DONE ===", flush=True)


if __name__ == "__main__":
    main()
