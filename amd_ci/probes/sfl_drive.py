"""SFL stage 1a, one precision of one model, successive halving. Results in --out.
Round 1: every arm at default / x2 / x4 (x0.5 too for the default and for arms whose update is larger), 1 seed.
Round 2: the default and the best 4 arms at their best rate and its two neighbours, 3 seeds; one more rate if the best is an edge.
Rates are picked on the "tune" half of the held-out rows, the verdict is read on the "report" half."""
import argparse, json, math, os, shutil, statistics as st, subprocess, sys, time
p = argparse.ArgumentParser()
p.add_argument("--model", required=True); p.add_argument("--load4", type=int, required=True); p.add_argument("--out", required=True)
p.add_argument("--budget-min", type=float, default=75); p.add_argument("--max-workers", type=int, default=4); p.add_argument("--timing", type=int, default=1)
p.add_argument("--steps", type=int, default=60); p.add_argument("--arms", default=""); p.add_argument("--data", default="finetome.json.xz"); p.add_argument("--keep", type=int, default=4)
p.add_argument("--probe-only", type=int, default=0); p.add_argument("--max-run-s", type=float, default=0, help="stop after the first run if it took longer")
a = p.parse_args()
t0 = time.time(); here = os.path.dirname(os.path.abspath(__file__)); H = a.steps; LR0 = 2.5e-4  # Studio's recipe rate for Qwen3-0.6B
a.out = os.path.abspath(a.out); data = a.data if os.path.isabs(a.data) else os.path.join(here, a.data)
BIG = {"base", "lp4", "lp16", "rslora", "olora", "pissa", "corda", "lora_ga"}
ARMS = ["base", "lp4", "lp16", "rslora", "dora", "olora", "eva", "gaussian"]
ARMS += ["warm0", "cosine", "constant", "wd0.1"] if a.load4 else ["pissa", "orthogonal", "lora_ga", "corda", "mica"]
if a.arms: ARMS = a.arms.split(",")
REWRITES = {"olora", "pissa", "corda", "lora_ga"}
R, GC = {}, 0

def job(arm, lr, seed, tag=""):
    lr = float(f"{lr:.4g}")
    return dict(id=f"{arm}-{lr:g}-s{seed}{tag}", arm=arm, lr=lr, seed=seed, h=H, gc=GC, step0=int(seed == 0 and not tag and lr == LR0 and (arm == "base" or arm in REWRITES)))

def launch(name, jobs, workers, deadline, graphs="0"):
    d = f"{a.out}/{name}"; os.makedirs(d, exist_ok=True)
    jobs = list({j["id"]: j for j in jobs if j["id"] not in R}.values())
    if not jobs or time.time() > deadline: return
    for f in ("taken", "plan.jsonl"): open(f"{d}/{f}", "w").close()
    with open(f"{d}/plan.jsonl", "w") as f: f.writelines(json.dumps(j) + "\n" for j in jobs)
    ps = []
    for i in range(min(workers, len(jobs))):
        env = dict(os.environ, UNSLOTH_COMPILE_LOCATION=f"{a.out}/cc_{i}", TOKENIZERS_PARALLELISM="false")
        if graphs is not None: env["UNSLOTH_BLOCK_CUDAGRAPHS"] = graphs  # recording graphs costs more than 60 short steps repay
        ps.append(subprocess.Popen([sys.executable, "-u", f"{here}/sfl_run.py", "--dir", d, "--model", a.model, "--data", data, "--load4", str(a.load4),
                                    "--worker", str(i), "--deadline", str(deadline)], env=env, stdout=open(f"{d}/worker{i}.log", "a"), stderr=subprocess.STDOUT))
    rcs = [q.wait() for q in ps]
    if os.path.exists(f"{d}/results.jsonl"):
        for l in open(f"{d}/results.jsonl"):
            r = json.loads(l); R[r["id"]] = r
    print(f"{name}: planned {len(jobs)}, done {sum(j['id'] in R for j in jobs)}, worker rc {rcs}, {(time.time() - t0) / 60:.1f} min", flush=True)
    oom = [j for j in jobs if "out of memory" in str(R.get(j["id"], {}).get("error", ""))]
    if oom and workers > 1:
        for j in oom: del R[j["id"]]
        launch(name + "_solo", oom, 1, deadline, graphs)

def val(arm, lr, seed, part="tune", tag=""):
    r = R.get(job(arm, lr, seed, tag)["id"])
    v = r["evals"].get(str(H), {}).get(part) if r and not r.get("error") else None
    return v if v is not None and math.isfinite(v) else None
def rates(arm): return sorted({r["lr"] for r in R.values() if r["arm"] == arm and not r.get("timing")})
def trio(arm, lr, part): return [val(arm, lr, s, part) for s in range(3)]
def mean3(arm, lr):
    v = trio(arm, lr, "tune"); return st.mean(v) if None not in v else None
def one(arm, lr): return val(arm, lr, 0)
def best(arm, f):
    c = [(f(arm, x), x) for x in rates(arm) if f(arm, x) is not None]
    return min(c) if c else None

end = t0 + 60 * a.budget_min; P0 = job("base", LR0, 0)["id"]
launch("probe", [job("base", LR0, 0)], 1, end); b = R.get(P0, {})
if "out of memory" in str(b.get("error", "")):
    GC = 1; R.clear(); launch("probe_gc", [job("base", LR0, 0)], 1, end); b = R.get(P0, {})
if not b or b.get("error") or not b["evals"][str(H)]["report"] < b["evals"]["0"]["report"]:
    print("PROBE FAILED", json.dumps(b)[:1500]); sys.exit(2)
card, need = b.get("card_gb", 0), b.get("peak_reserved_gb", 0) + 0.8
N = max(1, min(a.max_workers, (os.cpu_count() or 2) // 2, int(card * 0.92 / need) if card else 1))
print(f"PROBE {b.get('gpu')} card {card} GB, one run: peak {b.get('peak_gb')} GB allocated / {b.get('peak_reserved_gb')} GB reserved, step {b['step_ms']} ms, whole run {b['wall_s']} s, gc {GC} -> {N} workers", flush=True)

if a.max_run_s and b["wall_s"] > a.max_run_s: print(f"STOP: one run took {b['wall_s']} s, over the limit of {a.max_run_s:g} s"); sys.exit(3)
if a.probe_only: print("PROBE ONLY"); sys.exit(0)
launch("round1", [job(x, LR0 * m, 0) for m in (2, 4, 1, 0.5) for x in ARMS if m >= 1 or x in BIG], N, t0 + 60 * a.budget_min * 0.55)
print("== ROUND 1 (tune half, seed 0)", flush=True)
rank = sorted((best(x, one)[0], x) for x in ARMS if best(x, one))
for v, x in rank: print(f"R1 {x:10s} " + "  ".join(f"{l:g}:{one(x, l):.4f}" if one(x, l) is not None else f"{l:g}:FAILED" for l in rates(x)))
for x in ARMS:
    if not best(x, one): print(f"R1 {x:10s} NO RESULT", [r.get("error", "")[:200] for r in R.values() if r["arm"] == x][:1])
F = ["base"] + [x for _, x in rank if x != "base"][:a.keep]
bl = best("base", one)[1]
r2 = [job(x, best(x, one)[1], s) for s in range(3) for x in F] + [job("base", bl, 0, t) for t in ("-aa1", "-aa2")]
r2 += [job(x, best(x, one)[1] * m, s) for m in (2, 0.5) for s in range(3) for x in F]
launch("round2", r2, N, end)
def edge(x):
    c = best(x, mean3); l3 = [l for l in rates(x) if mean3(x, l) is not None]
    return None if not c else 0.5 if c[1] == l3[0] else 2 if c[1] == l3[-1] else None
launch("round2_edge", [job(x, best(x, mean3)[1] * edge(x), s) for x in F if edge(x) for s in range(3)], N, end)  # one more rate, same rule for every arm
launch("round2_default_rate", [job(x, LR0, s) for x in F for s in range(3)], N, end)

print("== ROUND 2: rate picked on the tune half; everything below is the report half, 3 seeds", flush=True)
bb = best("base", mean3); wins = []; missing = [x for x in ARMS if not best(x, one)] + [x for x in F if not best(x, mean3)]
if not bb: print("VERDICT undecided: the default has no rate with 3 seeds")
else:
    bv, bg = trio("base", bb[1], "report"), trio("base", bb[1], "gen"); spread = max(bv) - min(bv)
    aa = [val("base", bl, 0, "report", t) for t in ("", "-aa1", "-aa2")]
    print("A/A repeats of the default, seed 0:", [round(x, 5) for x in aa if x is not None], "| seed spread of the tuned default:", round(spread, 5))
    for x in F:
        c = best(x, mean3)
        if not c: print(f"R2 {x:10s} incomplete"); continue
        v, g = trio(x, c[1], "report"), trio(x, c[1], "gen"); d = [q - w for w, q in zip(v, bv)]; dg = st.mean(g) - st.mean(bg)
        forget = dg > max(bg) - min(bg)
        if x != "base" and st.mean(d) > spread and min(d) > 0 and not forget: wins.append(x)
        dv = trio(x, LR0, "report"); at = f"{st.mean(dv):.4f}" if None not in dv else "incomplete"
        print(f"R2 {x:10s} best {c[1]:g}{' EDGE' if edge(x) else ''} report {st.mean(v):.4f} (seeds {min(v):.4f}..{max(v):.4f}) gain {st.mean(d):+.4f} per seed {[round(q, 4) for q in d]}"
              f" general {st.mean(g):.4f} ({dg:+.4f}{' WORSE' if forget else ''}) | at {LR0:g}: {at}", flush=True)
    if wins: print("VERDICT beats the tuned default by more than its seed spread:", ", ".join(wins), "(the default's best rate is an EDGE: not settled)" if edge("base") else "")
    elif len(F) < 2 or any(x in F for x in missing): print("VERDICT undecided: a round 2 arm has no complete rate")
    else: print("VERDICT keep the defaults: no arm beats the tuned default by more than its seed spread")
    if missing: print("NOT TESTED:", ", ".join(dict.fromkeys(missing)))
if a.timing:
    tj = [dict(id=f"T{i}-{x}", arm=x, lr=LR0, h=40, seed=0, timing=1, gc=1) for i, x in enumerate(["base"] + F[1:] + ["base"])]
    launch("timing", tj, 1, time.time() + 600, None)
    for j in tj:
        r = R.get(j["id"], {}); print(f"TIME {j['arm']:10s} step {r.get('step_ms')} ms, peak {r.get('peak_gb')} GB, init {r.get('init_s')} s", r.get("error", "")[:200])
for i in range(8): shutil.rmtree(f"{a.out}/cc_{i}", ignore_errors=True)
print(f"SFL DONE {len(R)} runs, errors {sum(bool(r.get('error')) for r in R.values())}, {(time.time() - t0) / 60:.1f} min", flush=True)
