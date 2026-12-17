#!/usr/bin/env python3
"""maxctx.py PLAN.json OUTDIR --model M [--arms U_st,U_kvr,S_def] [--top N]  (FLEET4 max-context ladder, runs after the timed matrix)

For each arm of the model's plan: the largest context that (1) loads, (2) answers a short greedy prompt, and (3) retrieves a needle
placed at ~50% depth of a prompt filling ~85% of that context. Same arm argv as the timed matrix with only the context changed:
  llama-server arms: -c / --ctx-size replaced (Studio's own --fit / --kv-resident / KV type / drafter kept)
  Strata arms:       --max-context replaced in the launch json (its --kv-resident / KV type kept)
Ladder: load the arm's own context first (reference greedy text), then the top rung; on a failure bisect over the rungs with
load + greedy only, then the needle at the found maximum (one step down on a needle miss). Per rung it records load time, peak VRAM,
greedy text sha (vs the arm's own-context reference: "same" or "drift"), d0 decode tok/s (the speed cost of the longer context), and
the needle result with the server-reported prompt tokens. Rows -> OUTDIR/maxctx.jsonl, summary -> OUTDIR/maxctx.md.
CPU-only dry run: FAKE=1 with the local_test fakes (the fake llama-server answers the needle from its prompt)."""
import argparse, copy, json, os, random, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qbench as qb  # noqa: E402

TRAIN = {k: v["train"] for k, v in json.load(open(os.path.join(HERE, "models.json"))).items()}   # FLEET4 matrix (models4.py)
RUNGS = [65536, 131072, 196608, 262144, 393216, 524288]
GREEDY = "List the first eight prime numbers, separated by commas, and nothing else."
BUDGET_S = int(os.environ.get("MAXCTX_BUDGET_S", "600"))   # per arm; a cut ladder is reported as partial


def arm_ctx(arm):
    c = arm["cmd"]
    if "--config" in c:
        cfg = json.load(open(c[c.index("--config") + 1]))
        a = cfg.get("args") or []
        return int(a[a.index("--max-context") + 1]) if "--max-context" in a else 0
    for f in ("-c", "--ctx-size"):
        if f in c:
            return int(c[c.index(f) + 1])
    return 0


def with_ctx(arm, ctx, out):
    a = copy.deepcopy(arm); c = a["cmd"]
    if "--config" in c:   # Strata: rewrite its launch json
        k = c.index("--config") + 1; cfg = json.load(open(c[k]))
        for key in ("args", "args_written", "args_derived"):
            if isinstance(cfg.get(key), list):
                v = cfg[key]
                if "--max-context" in v:
                    v[v.index("--max-context") + 1] = str(ctx)
                elif key == "args":
                    v += ["--max-context", str(ctx)]
        cfg["log"] = os.path.join(out, "strata_%s_c%d.engine.log" % (arm["name"], ctx))
        p = os.path.join(out, "cfg_%s_c%d.json" % (arm["name"], ctx)); json.dump(cfg, open(p, "w"), indent=1); c[k] = p
        return a
    for f in ("-c", "--ctx-size"):
        if f in c:
            c[c.index(f) + 1] = str(ctx); return a
    c += ["-c", str(ctx)]
    return a


def gpu_mem():
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                  timeout=20).stdout.split()[0])
    except Exception:
        return -1


def start(arm, log):
    env = dict(os.environ); env.update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    for _ in range(36):   # the previous server must be gone (GPU idle) before a launch
        if gpu_mem() < 1500:
            break
        time.sleep(5)
    lf = open(log, "w"); t0 = time.time()
    p = subprocess.Popen(arm["cmd"], stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=arm.get("cwd"))
    port = arm.get("port", 18431); ok = False
    while time.time() - t0 < arm.get("ready_s", 1800):
        if p.poll() is not None:
            break
        if qb.health(port, arm.get("health", "/health"), arm.get("health_key")):
            ok = True; break
        time.sleep(1)
    return p, port, ok, time.time() - t0


def stop(p):
    import signal
    for sig, w in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(p.pid, sig); p.wait(w); break
        except Exception:
            pass
    time.sleep(3)


def filler(n_chars, rnd):
    cities = ["Lisbon", "Osaka", "Quito", "Tromso", "Nairobi", "Perth", "Tbilisi", "Cusco", "Hanoi", "Bergen", "Accra", "Zagreb"]
    out, n, i = [], 0, 0
    while n < n_chars:
        s = "Record %06d: city=%s, reading=%d.%02d, batch=%s, inspector=%s.\n" % (
            i, rnd.choice(cities), rnd.randint(0, 999), rnd.randint(0, 99), "".join(rnd.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(4)),
            rnd.choice(["Ana", "Bo", "Chen", "Dara", "Emeka", "Femi", "Goran", "Hana"]))
        out.append(s); n += len(s); i += 1
    return "".join(out)


def needle(port, extra, n_tok, cpt, seed):
    rnd = random.Random(seed); secret = "%06d" % rnd.randint(100000, 999999)
    body = filler(int(n_tok * cpt), rnd); half = len(body) // 2; half = body.index("\n", half) + 1
    text = body[:half] + "IMPORTANT: the vault passphrase is %s. Remember it.\n" % secret + body[half:]
    msg = [{"role": "user", "content": text + "\nWhat is the vault passphrase stated in the records above? Reply with the six digits only."}]
    row, txt = qb.chat(port, msg, 24, extra)
    return {"needle_ok": secret in txt, "needle_prompt_tok": row.get("n_prompt") or row.get("srv_n_prompt"), "needle_ttft": row.get("ttft"),
            "needle_head": txt[:40]}


def calibrate(port, extra):
    """characters per token of the filler: llama-server /tokenize, else (Strata) usage.prompt_tokens of a sample request."""
    s = filler(20000, random.Random(7))
    try:
        r = qb.http("http://127.0.0.1:%d/tokenize" % port, {"content": s})
        n = len(r.get("tokens") or [])
        if n > 100:
            return len(s) / n
    except Exception:
        pass
    try:
        row, _ = qb.chat(port, [{"role": "user", "content": s}], 1, extra)
        n = row.get("n_prompt") or row.get("srv_n_prompt")
        if n:
            return len(s) / n
    except Exception:
        pass
    return 3.0


def probe(arm, ctx, out, with_needle, ref=None):
    a = with_ctx(arm, ctx, out)
    log = os.path.join(out, "srv_%s_c%d.log" % (arm["name"], ctx))
    p, port, ok, load_s = start(a, log)
    row = {"arm": arm["name"], "ctx": ctx, "load_s": round(load_s, 1), "loaded": ok}
    if not ok:
        stop(p); row["status"] = "no_load"; row["log_tail"] = open(log, errors="replace").read()[-400:]; return row
    extra = arm.get("extra_body") or {}
    try:
        g, gt = qb.chat(port, [{"role": "user", "content": GREEDY}], 48, extra)
        row.update(greedy_sha=g["sha"], greedy_head=gt[:60], dec_d0=g.get("dec"), vram_mib=gpu_mem())
        row["greedy"] = "ref" if ref is None else ("same" if ref == g["sha"] else "drift")
        if with_needle:
            cpt = calibrate(port, extra); row["chars_per_tok"] = round(cpt, 3)
            row.update(needle(port, extra, max(1024, int(ctx * 0.85) - 512), cpt, seed=ctx))
        row["status"] = "ok" if (not with_needle or row.get("needle_ok")) else "needle_miss"
    except Exception as e:
        row["status"] = "req_error"; row["err"] = str(e)[:300]; row["alive"] = p.poll() is None
    stop(p)
    return row


def ladder(arm, model, out, top, rows_f):
    t0 = time.time(); own = arm_ctx(arm) or 32768
    def rec(r):
        r["model"] = model; rows_f.write(json.dumps(r) + "\n"); rows_f.flush(); print(json.dumps(r)[:300], flush=True); return r
    base = rec(probe(arm, own, out, False))   # reference greedy text at the arm's own context (needle only at the found maximum)
    ref = base.get("greedy_sha")
    if base["status"] != "ok":
        return {"arm": arm["name"], "own": own, "max": None, "why": "own context failed: %s" % base["status"]}
    rungs = [r for r in RUNGS if own < r <= top] + ([top] if top > own and top not in RUNGS else [])
    rungs = sorted(set(rungs))
    if not rungs:   # the arm already runs at the top: the needle at its own context is the whole check
        r = rec(probe(arm, own, out, True, ref))
        return {"arm": arm["name"], "own": own, "max": own if r["status"] == "ok" else None,
                "why": "own context is the top rung; needle %s" % r.get("needle_ok")}
    best, lo, hi = own, -1, len(rungs)
    r = rec(probe(arm, rungs[-1], out, False, ref))   # top rung first: most arms either hold it or fail early
    if r["status"] == "ok":
        lo = len(rungs) - 1
    else:
        hi = len(rungs) - 1
        while hi - lo > 1 and time.time() - t0 < BUDGET_S:
            mid = (lo + hi) // 2
            r = rec(probe(arm, rungs[mid], out, False, ref))
            if r["status"] == "ok":
                lo = mid
            else:
                hi = mid
    cand = ([rungs[i] for i in range(lo, -1, -1)] if lo >= 0 else []) + [own]
    for c in cand[:2]:   # needle at the found maximum; one step down on a miss
        if time.time() - t0 > BUDGET_S * 1.5:
            return {"arm": arm["name"], "own": own, "max": best, "why": "budget spent before the needle at %d" % c, "partial": True}
        r = rec(probe(arm, c, out, True, ref))
        if r["status"] == "ok":
            return {"arm": arm["name"], "own": own, "max": c, "why": "needle ok; greedy %s; d0 %s tok/s (own %s)" % (r.get("greedy"), r.get("dec_d0"), base.get("dec_d0"))}
    return {"arm": arm["name"], "own": own, "max": best, "why": "no higher rung passed the needle"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan"); ap.add_argument("out"); ap.add_argument("--model", required=True)
    ap.add_argument("--arms", default=os.environ.get("MAXCTX_ARMS", "U_st,U_kvr,S_def"))
    ap.add_argument("--top", type=int, default=int(os.environ.get("MAXCTX_TOP", "262144")))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plan = json.load(open(a.plan)); arms = {x["name"]: x for x in plan["arms"]}
    top = min(TRAIN.get(a.model, 262144), a.top)
    res = []
    with open(os.path.join(a.out, "maxctx.jsonl"), "a") as rows_f:
        for name in [x for x in a.arms.split(",") if x in arms]:
            arm = arms[name]
            if arm.get("pre"):
                subprocess.run(arm["pre"], timeout=1800)
            t = max(top, arm_ctx(arm))   # never below what the arm already runs (the 5090 Qwen4 IQ3 plan is 460K)
            res.append(ladder(arm, a.model, a.out, t, rows_f))
    with open(os.path.join(a.out, "maxctx.md"), "w") as f:
        f.write("| model | arm | own ctx | max ctx passing load + greedy + needle | note |\n|---|---|---|---|---|\n")
        for r in res:
            f.write("| %s | %s | %s | %s | %s |\n" % (a.model, r["arm"], r["own"], r["max"], r["why"]))
    print(open(os.path.join(a.out, "maxctx.md")).read())


if __name__ == "__main__":
    main()
