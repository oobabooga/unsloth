#!/usr/bin/env python3
"""bench170.py: llama-bench A/B for o1 r170a (GGML_CUDA_MOE_REDUCE_COL_GRID) on one AMD CI gfx1151 Linux runner.

Build: the same source as ab170.py (release source + AB170_PATCH, via build170.sh, BUILD170_TARGETS=llama-bench), in parallel with
the model download (Qwen4-35B-A3B UD-Q4_K_XL, sha256 checked). One binary serves both arms (A = switch unset, B = =1).
Per ub in --ubs: warm process (A, discarded), A/A pair 1 (2 A processes), --blocks ABBA blocks, A/A pair 2. Each process:
llama-bench -m Q4 -p 8192 -n 0 -ub UB -b max(2048,UB) -fa 1 -ngl 99 -r REPS -o json. Metric = avg_ts per process; the arm value is
the median over its processes. Out: out/bench170.json + bench170.md. Exit 0 = analysis done, 3 = NOT_RUN, 4 = harness.
"""
import argparse, json, os, statistics, subprocess, sys, time
import concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ab170 as M  # noqa: E402

K, log, SW = M.K, M.log, M.SW


def one(binp, env, model, ub, reps, O, tag):
    cmd = [os.path.join(binp, "llama-bench"), "-m", model, "-p", "8192", "-n", "0", "-ub", str(ub), "-b", str(max(2048, ub)),
           "-fa", "1", "-ngl", "99", "-r", str(reps), "-o", "json", "-v"]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800, encoding="utf-8", errors="replace")
    open(os.path.join(O, "lb_%s.log" % tag), "w", encoding="utf-8").write("$ %s\nrc %s\n%s\n--- stderr\n%s" % (" ".join(cmd), r.returncode, r.stdout, r.stderr))
    res = {"tag": tag, "ub": ub, "rc": r.returncode, "s": round(time.time() - t0, 1),
           "engaged": "GGML_CUDA_MOE_REDUCE_COL_GRID=1 engaged" in r.stderr,
           "engaged_prompt": ("n_tokens=%d" % ub) in r.stderr and "COL_GRID=1 engaged" in r.stderr}
    try:
        j = json.loads(r.stdout)
        x = [e for e in j if e.get("n_prompt") == 8192][0]
        res.update(avg_ts=x.get("avg_ts"), stddev_ts=x.get("stddev_ts"), samples_ts=x.get("samples_ts"))
    except Exception as e:  # noqa: BLE001
        res["err"] = "%s: %s" % (type(e).__name__, str(e)[:300])
    log(tag, {k: res.get(k) for k in ("rc", "avg_ts", "stddev_ts", "engaged", "s")})
    return res


def pct(b, a):
    return round(100.0 * (b / a - 1.0), 2) if a and b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--ubs", default="1024,2048")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    st = {"notes": []}
    sh = json.load(open(os.path.join(HERE, "model_sha.json"), encoding="utf-8"))
    md = os.path.join(W, "m", "q4q4")
    os.environ["BUILD170_TARGETS"] = "llama-bench"
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(K.fetch, "https://huggingface.co/%s/resolve/%s/%s" % (K.Q4, K.REV, f), os.path.join(md, os.path.basename(f)),
                          sh["%s@%s/%s" % (K.Q4, K.REV, f)][0]) for f in K.FILES[:2]]
        bf = ex.submit(M.build_fn(W, O, st))
        try:
            for f in futs:
                log(f.result())
            binp = bf.result()
        except Exception as e:  # noqa: BLE001
            json.dump({"verdict": "NOT_RUN", "err": str(e)}, open(os.path.join(O, "bench170.json"), "w"), indent=1)
            log("NOT RUN", e); sys.exit(3)
    model = os.path.join(md, os.path.basename(K.FILES[0]))
    for f in K.FILES[:2]:
        with open(os.path.join(md, os.path.basename(f)), "rb") as fh:
            while fh.read(1 << 24):
                pass
    env0 = dict(os.environ)
    env0["LD_LIBRARY_PATH"] = os.pathsep.join([binp, st["build"]["rocm_lib"], os.environ.get("LD_LIBRARY_PATH", "")])
    env0.pop(SW, None)
    envs = {"A": env0, "B": dict(env0, **{SW: "1"})}
    res = {"build": st["build"], "patch_sha256": st.get("patch_sha256"), "ub": {}}
    for ub in [int(x) for x in a.ubs.split(",") if x]:
        plan = [("w0", "A", "warm"), ("aa0", "A", "aa"), ("aa1", "A", "aa")]
        plan += [("ab%02d_%s" % (4 * b + i, arm), arm, "abba") for b in range(a.blocks) for i, arm in enumerate("ABBA")]
        plan += [("aa2", "A", "aa"), ("aa3", "A", "aa")]
        runs = []
        for tag, arm, role in plan:
            r = one(binp, envs[arm], model, ub, a.reps, O, "ub%d_%s" % (ub, tag)); r["arm"] = arm; r["role"] = role
            runs.append(r)
            json.dump(res | {"partial": runs}, open(os.path.join(O, "bench170.json"), "w"), indent=1)
        ok = [r for r in runs if r.get("avg_ts")]
        A = [r["avg_ts"] for r in ok if r["arm"] == "A" and r["role"] == "abba"]
        B = [r["avg_ts"] for r in ok if r["arm"] == "B"]
        AA = [r["avg_ts"] for r in ok if r["role"] == "aa"]
        ab = [r for r in runs if r["role"] == "abba"]
        blocks = []
        for b in range(a.blocks):
            blk = ab[4 * b: 4 * b + 4]
            if all(r.get("avg_ts") for r in blk):
                blocks.append(pct(sum(r["avg_ts"] for r in blk if r["arm"] == "B"), sum(r["avg_ts"] for r in blk if r["arm"] == "A")))
        mA, mB = (statistics.median(A) if A else None), (statistics.median(B) if B else None)
        pairs = [round(abs(pct(AA[i + 1], AA[i])), 2) for i in range(0, len(AA) - 1, 2)]
        Aall = A + AA
        d = pct(mB, mA)
        spread = max(pairs) if pairs else None
        arng = round(100 * (max(Aall) - min(Aall)) / statistics.median(Aall), 2) if len(Aall) > 1 else None
        u = {"A": [round(x, 2) for x in A], "B": [round(x, 2) for x in B], "AA": [round(x, 2) for x in AA],
             "median_A": round(mA, 2) if mA else None, "median_B": round(mB, 2) if mB else None, "delta_pct": d,
             "block_delta_pct": blocks, "aa_pair_spreads_pct": pairs, "aa_spread_pct": spread, "A_range_pct": arng,
             "delta_minus_aa_pct": round(d - spread, 2) if d is not None and spread is not None else None,
             "delta_minus_A_range_pct": round(d - arng, 2) if d is not None and arng is not None else None,
             "B_engaged": [r["engaged"] for r in runs if r["arm"] == "B"], "A_engaged": [r["engaged"] for r in runs if r["arm"] == "A"],
             "failed_runs": [r["tag"] for r in runs if not r.get("avg_ts")],
             "within_process_stddev_ts": [round(r.get("stddev_ts") or 0, 2) for r in ok]}
        u["pass"] = bool(d is not None and spread is not None and d > spread and all(u["B_engaged"]) and not any(u["A_engaged"]))
        res["ub"][str(ub)] = u
        res["runs_ub%d" % ub] = runs
    res["verdict"] = "PASS" if res["ub"] and all(u["pass"] for u in res["ub"].values()) else "FAIL"
    json.dump(res, open(os.path.join(O, "bench170.json"), "w"), indent=1)
    L = ["# o1 r170a llama-bench pp8192 A/B: %s" % res["verdict"], "", "build: %s" % json.dumps(res["build"])]
    for ub, u in res["ub"].items():
        L += ["", "## ub %s" % ub, "A %s" % u["A"], "B %s" % u["B"], "AA %s" % u["AA"],
              "median A %s B %s delta %s%% blocks %s" % (u["median_A"], u["median_B"], u["delta_pct"], u["block_delta_pct"]),
              "A/A pairs %s -> spread %s%%; delta - spread %s%%; A range %s%%, delta - A range %s%%" % (
                  u["aa_pair_spreads_pct"], u["aa_spread_pct"], u["delta_minus_aa_pct"], u["A_range_pct"], u["delta_minus_A_range_pct"]),
              "engaged B %s / A %s, failed %s, pass %s" % (u["B_engaged"], u["A_engaged"], u["failed_runs"], u["pass"])]
    open(os.path.join(O, "bench170.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    print("=== BENCH170 DONE %s ===" % res["verdict"], flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
