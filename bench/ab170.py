#!/usr/bin/env python3
"""ab170.py: o1 r170a verify (GGML_CUDA_MOE_REDUCE_COL_GRID) on one AMD CI gfx1151 Linux runner, one job, one binary.

0. Build: public r14.2 release source b13171-mix-036ab38 (sha256 checked) + 170a patch, HIP gfx1151, llama-server and
   test-backend-ops (build170.sh), in parallel with the model download and Studio's capture venv (rocprof_pp8k.setup).
1. Op tests (-b ROCm0): MOE_REDUCE with the switch unset / =1 / =2, MOE_SCALE_REDUCE with GGML_CUDA_MOE_SCALE_REDUCE=1 and the
   switch unset / =1. Every case OK; =1 logs `engaged`; =2 logs only `0 of N values differ`.
2. Studio Auto argv (captured on this host against the built llama-server), fresh server per run, cache_prompt false:
   one discarded warm run (A), ABBA x3 (A = switch unset, B = switch 1), then an A/A pair. Each run: warmup, pp8k (64 tok out,
   greedy), short-prompt d0 decode (128 tok, greedy). Metric prompt tok/s; decode predicted tok/s; greedy md5 per arm.
3. One server run with the switch =2 (verify) on the pp8k prompt: every verify line must say 0 values differ.
4. rocprofv3 traced pp8k, A then B: median us of the MoE reduction at the ub-1024 shape (n_tokens 1024, n_embd 2048, k 8).

Gates (all must hold for PASS): op tests; verify 0 diff (op test + server); B kernel moe_weighted_reduction_cg4_f32 at
1024 tokens median <= 600 us; pp8k median delta B vs A >= +3% and > the A/A pair spread; d0 decode delta >= -max(2%, A range);
greedy pp8k + d0 text identical across all A and B runs; engagement line in every B log and in no A log.
Exit 0 = analysis complete (PASS or FAIL, see out/ab170.json "verdict"), 3 = NOT_RUN (setup), 4 = harness error.
"""
import argparse, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rocprof_pp8k as R  # noqa: E402
import summ_rocprof as SR  # noqa: E402

K = R.K
log = R.log
SRC = K.REL + "llama.cpp-source-b13171-mix-036ab38.tar.gz"
SRC_SHA = "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2"
PATCH = os.path.join(HERE, os.environ.get("AB170_PATCH", "170a-moe-reduce-col-grid.patch"))
PATCH_SHA_PREFIX = os.environ.get("AB170_PATCH_SHA", "15f8afdd462a")
PORTED = os.environ.get("AB170_PORTED") == "1"  # the ported pin (no =2 verify mode, no id_scale col grid)
LP = {"logprobs": True, "top_logprobs": 5}
SW = "GGML_CUDA_MOE_REDUCE_COL_GRID"
ENG = "GGML_CUDA_MOE_REDUCE_COL_GRID=1 engaged: reduce n_embd=2048 n_expert_used=8 n_tokens=1024"
VER_RE = re.compile(r"GGML_CUDA_MOE_REDUCE_COL_GRID verify (\S+): (\d+) of (\d+) values differ")
D0 = ("Write a 300-word story about a lighthouse keeper who finds a message in a bottle.", 128)
ARM_ENV = {"A": {SW: ""}, "B": {SW: "1"}, "V": {SW: "2"}}


def build_fn(W, O, st):
    def f():
        tgz = os.path.join(W, "dl", os.path.basename(SRC))
        log(K.fetch(SRC, tgz, SRC_SHA))
        import hashlib
        ps = hashlib.sha256(open(PATCH, "rb").read()).hexdigest()
        st["patch_sha256"] = ps
        if not ps.startswith(PATCH_SHA_PREFIX):
            raise RuntimeError("patch sha %s does not start with %s" % (ps, PATCH_SHA_PREFIX))
        t0 = time.time()
        r = subprocess.run(["bash", os.path.join(HERE, "build170.sh"), W, tgz, PATCH], capture_output=True, text=True, timeout=3600,
                           encoding="utf-8", errors="replace")
        open(os.path.join(O, "build170.stdout.txt"), "w", encoding="utf-8").write(r.stdout + r.stderr)
        log("build170 rc", r.returncode, "%.0f s" % (time.time() - t0), r.stdout[-1500:])
        if r.returncode != 0:
            raise RuntimeError("build170 rc %s: %s" % (r.returncode, (r.stdout + r.stderr)[-800:]))
        st["build"] = json.load(open(os.path.join(O, "build.json"), encoding="utf-8"))
        return st["build"]["bin"]
    return f


def optests(binp, env, O):
    tbo = os.path.join(binp, "test-backend-ops")
    cfgs = [("mr_unset", "MOE_REDUCE", {SW: ""}), ("mr_1", "MOE_REDUCE", {SW: "1"}), ("mr_2", "MOE_REDUCE", {SW: "2"}),
            ] if not PORTED else [("mr_unset", "MOE_REDUCE", {SW: ""}), ("mr_1", "MOE_REDUCE", {SW: "1"})]
    cfgs += [("msr_unset", "MOE_SCALE_REDUCE", {"GGML_CUDA_MOE_SCALE_REDUCE": "1", SW: ""}),
            ("msr_1", "MOE_SCALE_REDUCE", {"GGML_CUDA_MOE_SCALE_REDUCE": "1", SW: "1"})]
    res = {}
    for tag, op, ex in cfgs:
        e = R.apply_env(env, ex)
        t0 = time.time()
        try:
            r = subprocess.run([tbo, "-o", op, "-b", "ROCm0"], capture_output=True, text=True, env=e, timeout=1800,
                               encoding="utf-8", errors="replace")
            txt, rc = r.stdout + r.stderr, r.returncode
        except subprocess.TimeoutExpired as te:
            txt, rc = "TIMEOUT %s" % te, -9
        open(os.path.join(O, "optest_%s.log" % tag), "w", encoding="utf-8").write(txt)
        txt = re.sub(r"\x1b\[[0-9;]*m", "", txt)  # test-backend-ops colours OK / FAIL
        oks = [ln.strip() for ln in txt.splitlines() if re.search(r"^\s+%s\(.*\):.*\bOK\b" % op, ln)]
        bad = [ln.strip() for ln in txt.splitlines() if re.search(r"^\s+%s\(.*\):.*\b(FAIL|ERR)" % op, ln)]
        m = re.search(r"(\d+)/(\d+) tests passed", txt)
        ver = [(n, int(d), int(t)) for n, d, t in VER_RE.findall(txt)]
        d = {"op": op, "env": ex, "rc": rc, "s": round(time.time() - t0, 1), "ok": len(oks), "fail": len(bad), "fail_lines": bad[:10],
             "passed": m.group(0) if m else None, "backend_ok": bool(re.search(r"Backend ROCm0:.*OK", txt)),
             "engaged": [ln.strip() for ln in txt.splitlines() if "engaged" in ln and SW in ln][:4],
             "verify_lines": len(ver), "verify_diff_total": sum(x[1] for x in ver),
             "has_qwen4_case": any("n_embd=2048,n_expert_used=8,n_tokens=1024" in x for x in oks)}
        d["pass"] = (rc == 0 and d["fail"] == 0 and d["ok"] > 0 and bool(m) and m.group(1) == m.group(2)
                     and (ex.get(SW) != "1" or op != "MOE_REDUCE" or bool(d["engaged"])) and (ex.get(SW) != "2" or (d["verify_lines"] > 0 and d["verify_diff_total"] == 0)))
        res[tag] = d
        log("optest", tag, {k: d[k] for k in ("rc", "ok", "fail", "passed", "engaged", "verify_lines", "verify_diff_total", "pass")})
    return res


def srv_text(O, run):
    try:
        return open(os.path.join(O, run["log"]), encoding="utf-8", errors="replace").read()
    except Exception:  # noqa: BLE001
        return ""


def kern(td, run):
    """MoE reduction kernels in the measured pp8k window: per (kernel, n_tokens) calls + median us. Stock grid: tokens on x
    (n_tok = Grid_X / WG_X); col grid (_cg): tokens on y (n_tok = Grid_Y / WG_Y, capped at 65535). rocprofv3 grids are in
    work-items. Also per-kernel totals in the window (for the 'no other kernel moved' check)."""
    import glob
    kp = sorted(glob.glob(os.path.join(td, "**", "*kernel_trace.csv"), recursive=True))
    k = SR.read_csv(kp)
    w = SR.pick_window(k, {"traced": run}) if k else None
    if not w:
        return {"error": "no window", "csv": kp}
    lo, hi = w["lo"], w["hi"]
    per, tot = {}, {}
    for s, e, r in k:
        if not (s >= lo and e <= hi):
            continue
        nm = r.get("Kernel_Name", "?"); base = nm.split("(")[0].strip()
        t = tot.setdefault(SR.short(nm, 90), [0, 0]); t[0] += 1; t[1] += e - s
        if "moe_weighted_reduction" not in base:
            continue
        try:
            gx, gy, wx, wy = (int(r[c]) for c in ("Grid_Size_X", "Grid_Size_Y", "Workgroup_Size_X", "Workgroup_Size_Y"))
        except (KeyError, ValueError):
            continue
        ntok = gy // max(wy, 1) if "_cg" in base else gx // max(wx, 1)
        per.setdefault((base, ntok, gx, gy), []).append((e - s) / 1e3)
    shapes = [{"kernel": b, "n_tok": n, "grid": [gx, gy], "calls": len(v), "median_us": round(statistics.median(v), 1),
               "total_ms": round(sum(v) / 1e3, 2)} for (b, n, gx, gy), v in sorted(per.items(), key=lambda x: -sum(x[1]))]
    return {"window": {kk: w[kk] for kk in ("method", "kernels_in")}, "window_ms": round((hi - lo) / 1e6, 1), "moe_shapes": shapes,
            "moe_total_ms": round(sum(sum(v) for v in per.values()) / 1e3, 2),
            "kernel_totals_ms": {nm: [c, round(t / 1e6, 3)] for nm, (c, t) in sorted(tot.items(), key=lambda x: -x[1][1])[:40]}}


def pct(b, a):
    return round(100.0 * (b / a - 1.0), 2) if a and b else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--no-trace", action="store_true")
    ap.add_argument("--aa-pairs", type=int, default=1)
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    st = {"tag": K.TAG, "rev": K.REV, "notes": [], "outcome": "NOT_RUN"}
    sp = os.path.join(O, "status.json")
    save = lambda: json.dump(st, open(sp, "w", encoding="utf-8"), indent=1)  # noqa: E731
    save()
    rp = R.find_rocprof(); st["rocprofv3"] = rp
    flag_sets = None
    if rp:
        flag_sets, st["rocprofv3_help_flags"] = R.accepted_flags(rp, O)
    else:
        st["notes"].append("rocprofv3 not found: kernel gate NOT RUN")
    save()
    cmd, env, prompt = R.setup(W, O, st, save, bins_fn=build_fn(W, O, st), lib_dirs=lambda: [st["build"]["rocm_lib"]])
    env.pop(SW, None)
    if SW in (st.get("studio") or {}).get("env_added", {}):
        st["notes"].append("Studio env sets %s itself" % SW)
    binp = st["build"]["bin"]
    res = {"build": st["build"], "patch_sha256": st.get("patch_sha256")}
    res["optests"] = optests(binp, env, O); save()
    # ---- untraced A/B
    aa = lambda k: [("aa%d" % (2 * k), "A"), ("aa%d" % (2 * k + 1), "A")]  # noqa: E731
    plan = [("w0", "A")] + (aa(0) if a.aa_pairs >= 2 else []) + [(None, x) for _ in range(a.blocks) for x in "ABBA"] + aa(1 if a.aa_pairs >= 2 else 0)
    runs = []
    for i, (tag, arm) in enumerate(plan):
        t = tag or "ab%02d_%s" % (i, arm)
        r = R.one_run(t, cmd, R.apply_env(env, ARM_ENV[arm]), prompt, O, 1500, pp_tokens=64, decode=D0, pp_extra=LP)
        r["arm"] = arm; r["role"] = "warm" if tag == "w0" else ("aa" if tag else "abba")
        txt = srv_text(O, r)
        r["engaged_prompt"] = ENG in txt; r["engaged_any"] = (SW + "=") in txt and "engaged" in txt
        runs.append(r)
        json.dump(runs, open(os.path.join(O, "runs_ab.json"), "w", encoding="utf-8"), indent=1)
    # ---- verify (=2)
    v = {"status": "skipped (ported pin has no =2 mode)", "log": ""} if PORTED else R.one_run("verify2", cmd, R.apply_env(env, ARM_ENV["V"]), prompt, O, 1500, pp_tokens=2)
    vt = srv_text(O, v) if v.get("log") else ""
    vl = [(n, int(d), int(t)) for n, d, t in VER_RE.findall(vt)]
    res["verify_server"] = {"status": v.get("status"), "lines": len(vl), "diff_total": sum(x[1] for x in vl),
                            "max_n": max((x[2] for x in vl), default=0), "nonzero": [x for x in vl if x[1]][:10],
                            "sample": [ln for ln in vt.splitlines() if "verify" in ln and SW in ln][:6]}
    # ---- traced A, B
    res["trace"] = {}
    if rp and not a.no_trace:
        for arm in "AB":
            td = os.path.join(O, "rocprof_%s" % arm)
            tr = R.traced("traced_%s" % arm, rp, flag_sets, cmd, R.apply_env(env, ARM_ENV[arm]), prompt, O, td)
            json.dump({"traced": tr, "untraced": [x for x in runs if x["arm"] == arm and x["role"] == "abba"]},
                      open(os.path.join(O, "run_traced_%s.json" % arm), "w", encoding="utf-8"), indent=1)
            subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ_rocprof.py"), "--trace-dir", td, "--run",
                            os.path.join(O, "run_traced_%s.json" % arm), "--out", os.path.join(O, "summ_rocprof_%s" % arm)],
                           capture_output=True, text=True, timeout=1800)
            res["trace"][arm] = {"status": tr.get("status"), "flag_set": tr.get("flag_set"),
                                 "pp_tps": (tr.get("pp8k") or {}).get("prompt_per_second"), "kern": kern(td, tr)}
            save()
    # ---- analysis
    ab = [r for r in runs if r["role"] == "abba"]
    okr = lambda rs: [r for r in rs if r.get("status") == "ok"]  # noqa: E731
    if len(okr(ab)) != len(ab) or len(ab) < 4:
        st["notes"].append("HARNESS: %d of %d ABBA runs not ok" % (len(ab) - len(okr(ab)), len(ab)))
    pp = lambda r: (r.get("pp8k") or {}).get("prompt_per_second")  # noqa: E731
    dd = lambda r: (r.get("d0") or {}).get("predicted_per_second")  # noqa: E731
    A = [pp(r) for r in okr(ab) if r["arm"] == "A"]; B = [pp(r) for r in okr(ab) if r["arm"] == "B"]
    AA = [pp(r) for r in okr(runs) if r["role"] == "aa"]
    Aall = A + AA
    dA = [dd(r) for r in okr(ab) if r["arm"] == "A"] + [dd(r) for r in okr(runs) if r["role"] == "aa"]
    dB = [dd(r) for r in okr(ab) if r["arm"] == "B"]
    blocks = []
    for bi in range(a.blocks):
        blk = ab[4 * bi: 4 * bi + 4]
        if all(r.get("status") == "ok" for r in blk):
            sa = sum(pp(r) for r in blk if r["arm"] == "A"); sb = sum(pp(r) for r in blk if r["arm"] == "B")
            blocks.append(pct(sb, sa))
    med = lambda x: round(statistics.median(x), 2) if x else None  # noqa: E731
    rng = lambda x: round(100.0 * (max(x) - min(x)) / statistics.median(x), 2) if len(x) >= 2 else None  # noqa: E731
    P = {"A": [round(x, 2) for x in A], "B": [round(x, 2) for x in B], "AA": [round(x, 2) for x in AA],
         "warm": pp(runs[0]) if runs and runs[0].get("status") == "ok" else None,
         "median_A": med(A), "median_B": med(B), "delta_pct": pct(med(B), med(A)), "block_delta_pct": blocks,
         "aa_pair_spreads_pct": [round(abs(pct(AA[i + 1], AA[i])), 2) for i in range(0, len(AA) - 1, 2)],
         "aa_pair_spread_pct": max([round(abs(pct(AA[i + 1], AA[i])), 2) for i in range(0, len(AA) - 1, 2)], default=None), "A_all_range_pct": rng(Aall),
         "B_range_pct": rng(B)}
    Dd = {"A": [round(x, 2) for x in dA if x], "B": [round(x, 2) for x in dB if x], "median_A": med([x for x in dA if x]),
          "median_B": med([x for x in dB if x]), "A_range_pct": rng([x for x in dA if x])}
    Dd["delta_pct"] = pct(Dd["median_B"], Dd["median_A"])
    Dd["draft_accept"] = {arm: [((r.get("d0") or {}).get("draft_n_accepted"), (r.get("d0") or {}).get("draft_n")) for r in okr(runs) if r["arm"] == arm]
                          for arm in "AB"}
    md5 = lambda arm, k: sorted({(r.get(k) or {}).get("text_md5") for r in okr(runs) if r["arm"] == arm})  # noqa: E731
    G = {k: {"A": md5("A", k), "B": md5("B", k)} for k in ("pp8k", "d0")}
    lpm = lambda arm: sorted({str((r.get("pp8k") or {}).get("logprobs_md5")) for r in okr(runs) if r["arm"] == arm})  # noqa: E731
    G["pp8k_logprobs"] = {"A": lpm("A"), "B": lpm("B")}
    G["pp8k_logprobs"]["identical"] = len(G["pp8k_logprobs"]["A"]) == 1 and G["pp8k_logprobs"]["A"] == G["pp8k_logprobs"]["B"] and G["pp8k_logprobs"]["A"] != ["None"]
    for k in ("pp8k", "d0"):
        G[k]["identical"] = len(G[k]["A"]) == 1 and G[k]["A"] == G[k]["B"]
        G[k]["sample"] = next(((r.get(k) or {}).get("text") or "")[:300] for r in okr(runs))
        G[k]["n_tokens"] = sorted({(r.get(k) or {}).get("predicted_n") for r in okr(runs)})
    E = {"B_engaged": [r["engaged_prompt"] for r in runs if r["arm"] == "B"], "A_engaged_any": [r["engaged_any"] for r in runs if r["arm"] == "A"]}
    res.update({"runs": [{k: r.get(k) for k in ("tag", "arm", "role", "status", "load_s")} | {
        "pp_tps": pp(r), "prompt_ms": (r.get("pp8k") or {}).get("prompt_ms"), "d0_tps": dd(r)} for r in runs],
        "pp8k": P, "d0": Dd, "greedy": G, "engagement": E})
    # gates
    g = {}
    g["optests"] = all(x["pass"] for x in res["optests"].values())
    if not PORTED:
        g["verify_server"] = res["verify_server"]["lines"] > 0 and res["verify_server"]["diff_total"] == 0
    else:
        g["logprobs_identical"] = G["pp8k_logprobs"]["identical"]
    kb = ((res["trace"].get("B") or {}).get("kern") or {}).get("moe_shapes") or []
    ka = ((res["trace"].get("A") or {}).get("kern") or {}).get("moe_shapes") or []
    cg4 = [x for x in kb if x["kernel"] == "moe_weighted_reduction_cg4_f32" and x["n_tok"] == 1024]
    stock_a = [x for x in ka if x["kernel"] == "moe_weighted_reduction_f32" and x["n_tok"] == 1024]
    stock_b = [x for x in kb if x["kernel"] == "moe_weighted_reduction_f32" and x["n_tok"] >= 64]
    res["kernel_gate"] = {"B_cg4_1024": cg4, "A_stock_1024": stock_a, "B_stock_prompt_calls": sum(x["calls"] for x in stock_b)}
    g["kernel"] = bool(cg4) and cg4[0]["median_us"] <= 600 and not stock_b
    P["delta_minus_aa_pct"] = round(P["delta_pct"] - P["aa_pair_spread_pct"], 2) if P["delta_pct"] is not None and P["aa_pair_spread_pct"] is not None else None
    P["delta_minus_A_range_pct"] = round(P["delta_pct"] - P["A_all_range_pct"], 2) if P["delta_pct"] is not None and P["A_all_range_pct"] is not None else None
    g["pp8k"] = P["delta_pct"] is not None and P["delta_pct"] >= 3.0 and P["aa_pair_spread_pct"] is not None and P["delta_pct"] > P["aa_pair_spread_pct"]
    g["d0_no_regress"] = Dd["delta_pct"] is not None and Dd["delta_pct"] >= -max(2.0, Dd["A_range_pct"] or 0)
    g["greedy"] = G["pp8k"]["identical"] and G["d0"]["identical"]
    g["engagement"] = bool(E["B_engaged"]) and all(E["B_engaged"]) and not any(E["A_engaged_any"])
    res["gates"] = g
    harness = [n for n in st["notes"] if n.startswith("HARNESS")]
    res["verdict"] = "HARNESS_ERROR" if harness else ("PASS" if all(g.values()) else "FAIL")
    res["failed_gates"] = [k for k, val in g.items() if not val]
    res["notes"] = st["notes"]
    json.dump(res, open(os.path.join(O, "ab170.json"), "w", encoding="utf-8"), indent=1)
    L = ["# o1 r170a AMD CI gfx1151: %s" % res["verdict"], "", "gates: %s" % json.dumps(g), "",
         "build: %s" % json.dumps(st["build"]), "",
         "pp8k tok/s A %s | B %s | AA %s | warm %s" % (P["A"], P["B"], P["AA"], P["warm"]),
         "median A %s B %s delta %s%% blocks %s A/A pair %s%% A range %s%%" % (P["median_A"], P["median_B"], P["delta_pct"],
                                                                             P["block_delta_pct"], P["aa_pair_spread_pct"], P["A_all_range_pct"]),
         "d0 tok/s A %s | B %s | delta %s%% (A range %s%%)" % (Dd["A"], Dd["B"], Dd["delta_pct"], Dd["A_range_pct"]),
         "greedy: %s" % json.dumps({k: {kk: G[k].get(kk) for kk in ("A", "B", "identical", "n_tokens")} for k in G}),
         "delta - max A/A pair spread %s%%, delta - A range %s%%, A/A pairs %s" % (P["delta_minus_aa_pct"], P["delta_minus_A_range_pct"], P["aa_pair_spreads_pct"]),
         "verify server: %s" % json.dumps(res["verify_server"])[:800], "", "optests:"]
    L += ["  %s: %s" % (t, json.dumps({k: d[k] for k in ("rc", "ok", "fail", "passed", "verify_lines", "verify_diff_total", "pass")}))
          for t, d in res["optests"].items()]
    L += ["", "kernel gate: %s" % json.dumps(res["kernel_gate"])]
    for arm in res["trace"]:
        L += ["trace %s: pp %s, moe shapes %s" % (arm, res["trace"][arm]["pp_tps"], json.dumps((res["trace"][arm]["kern"] or {}).get("moe_shapes"))[:1500])]
    open(os.path.join(O, "ab170.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
    st["outcome"] = res["verdict"]; save()
    print("=== AB170 DONE %s ===" % res["verdict"], flush=True)
    sys.exit(4 if harness else 0)


if __name__ == "__main__":
    main()
