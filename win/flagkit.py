#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""flagkit.py ARMS.json --gfx gfx1151|gfx1201 --work DIR [--models DIR] [--bins DIR] [--rounds 3] [--only ink,g26] [--phases get,bits,bench,kld,judge]
Writing speed of Inkling 2 and Gemma-4-26B after a long prompt on Radeon (ROCm), as Studio starts them. The arms differ by environment variables only. Python stdlib only.
get    public model files (sha256 checked, anonymous) and the public package; --bins DIR = an own build instead
bench  fresh server per arm and round, arms in turns: 8K prompt, new text, a story after 16K tokens, 3 chat turns (qbench.py)
kld    16K tokens against the CPU, 3 tokens per step (the size of a writing step with 2 drafts), and the prompt step for scale
LIMITS (fixed before any run; ms per step = writing time / (tokens - accepted drafts), so it does not depend on which text an arm writes)
 VOID   a launch, request or log mark is missing, or today against itself (S, S2) differs by more than 2% in ms per step after 16K, by more than 1% in the chat (30 turns; 12-28)
 REPEAT 12-28 05:30, the last one: the run before read the kernels of the new launch from the disk for the first time inside a counted 8K prompt (1.7 s, one start of four), today's launch had a warm-up start. Now both get one; 8 rounds, no chat cell (passed: 1.006x), limits as before
 SPEED  the number an arm is meant for ("gain", as a rule ms per step after 16K) at least 1.01 times faster than the mean of S and S2 and by more than today differs from itself;
        everything else (new text, chat, prompts of 8K and 16K) at most 1% + noise slower; lowest free graphics memory at least 256 MiB, or not below today's
 TEXT   the pairs in "same_text" write the same text in every request in which S and S2 do
 KLD    mean of the new arm at most 1.10 x the larger of today's two, same top token at most 0.3 points below the lower of them; equal numbers are fine (same bits, the log mark shows that the switch acted)"""
import argparse, collections, glob, hashlib, json, os, re, statistics as st, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); SCEN = ("pp8k", "d0", "d16k"); TURNS = 30   # 12-28: the launch with prompt batches of 1,024 tokens, which Studio picks when PyTorch knows the card; all cells, 30 chat turns
ap = argparse.ArgumentParser(); ap.add_argument("arms"); ap.add_argument("--gfx", default="gfx1151"); ap.add_argument("--work", default="."); ap.add_argument("--models"); ap.add_argument("--bins")
ap.add_argument("--refdir"); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--only", default="ink,g26"); ap.add_argument("--phases", default="get,bits,bench,kld,judge"); ap.add_argument("--port", default="18431"); ap.add_argument("--selftest", action="store_true"); a = ap.parse_args()
C = json.load(open(a.arms)); P = json.load(open(H + "/plans.json")); W = os.path.abspath(a.work); O = W + "/out"; M = os.path.abspath(a.models or W + "/m"); B = os.path.abspath(a.bins or W + "/bins"); G = a.gfx; os.makedirs(O, exist_ok=True)
for k in list(os.environ):
    if k.startswith(("LLAMA_", "GGML_")) or "TOKEN" in k: del os.environ[k]
os.environ["ROCR_VISIBLE_DEVICES"] = os.environ.get("ROCR_VISIBLE_DEVICES", "0"); LIB = {"LD_LIBRARY_PATH": B}; only = a.only.split(",")
RAM = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def fetch(url, p, want):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for _ in range(4):
        if os.path.exists(p) and sha(p) == want: log("have", p); return
        r = subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", p, url]); log("download", os.path.basename(p), "rc", r.returncode)
    sys.exit("STOP: cannot get " + p)


def get():
    if C["package"] and not a.bins:
        u, s = C["package"][G]; fetch(u, W + "/dl/p.tgz", s); os.makedirs(B, exist_ok=True); subprocess.run(["tar", "xzf", W + "/dl/p.tgz", "-C", B], check=True)
    if any(C[m]["kld"].get(G) for m in only):   # the reference comes from the package for processors: with AVX-512 the processor part of the ROCm package computes wrongly or crashes
        u, s = C["cpu_package"]; fetch(u, W + "/dl/c.tgz", s); os.makedirs(W + "/bins_cpu", exist_ok=True); subprocess.run(["tar", "xzf", W + "/dl/c.tgz", "-C", W + "/bins_cpu"], check=True)
    for l in open(H + "/files.tsv"):
        k, f, size, s, u = l.rstrip("\n").split("\t")
        if (k in only or k == "ink" and {"inknd", "ink16"} & set(only)) and not (os.path.exists(f"{M}/{k}/{f}") and os.path.getsize(f"{M}/{k}/{f}") == int(size)): fetch(u, f"{M}/{k}/{f}", s)


def bits(): pass


def bench(m):
    p = P[m]; g = p[G]; arms = []
    for n, e in C[m]["arms"]:
        cmd = [B + "/llama-server", "-m", M + "/" + p["model"]] + [x.replace("{m}", M).replace("18431", a.port) for x in g["argv"]] + ["--chat-template-kwargs", json.dumps(p["kwargs"])]
        arms.append({"name": n, "cmd": cmd, "port": int(a.port), "ready_s": 1500, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}, "env": dict(g["env"], **LIB, **e), "studio_warm": True})
    json.dump({"prompts": H + "/prompts.json", "rounds": a.rounds, "arms": arms}, open(f"{W}/plan_{m}.json", "w"), indent=1); b = 0
    for d in os.listdir("/sys/class/drm") if os.path.isdir("/sys/class/drm") else []:
        try: b += int(open(f"/sys/class/drm/{d}/device/mem_info_vram_used").read()) // 1048576 if re.fullmatch(r"card\d+", d) else 0
        except (OSError, ValueError): pass
    w = json.load(open(f"{W}/plan_{m}.json")); w["arms"] = w["arms"][:2]; json.dump(w, open(f"{W}/warm_{m}.json", "w")); log("one start of each launch that does not count", m); subprocess.run([sys.executable, "-u", H + "/qbench.py", "run", f"{W}/warm_{m}.json", f"{W}/warm_{m}", "--scen", ",".join(SCEN), "--rounds", "1"], env=dict(os.environ, QB_CHAT_TURNS=str(TURNS), QB_NDEC="256", QB_VRAM_BASE=str(b)))   # 12-27: the first start after a pause of the card wrote 5% slower
    log("bench", m); subprocess.run([sys.executable, "-u", H + "/qbench.py", "run", f"{W}/plan_{m}.json", f"{O}/{m}", "--scen", ",".join(SCEN), "--rounds", str(a.rounds)], env=dict(os.environ, QB_CHAT_TURNS=str(TURNS), QB_NDEC="256", QB_VRAM_BASE=str(b)))


def kld(m):
    # llama-perplexity runs one chat, so its window cache has only 1,280 places (1,024 visible + 256): the card then keeps today's kernel, both arms are equal and a good switch looks dead.
    # "kld_args" (--swa-full, both arms) gives the window layers a long cache with hidden places, as four chat slots do.
    if not C[m]["kld"].get(G): return
    p = P[m]; e = dict(C[m]["arms"]); txt = W + "/kld.txt"; open(txt, "w").write("\n\n".join(r["d16k"] for r in json.load(open(H + "/prompts.json"))["rounds"][:4]) if not C[m].get("kld_file") else open(H + "/" + C[m]["kld_file"]).read()); ref = (os.path.abspath(a.refdir) + f"/ref_{m}.bin") if a.refdir else W + "/ref.bin"; R = {}   # --refdir: two runs of the same models and text share one CPU reference
    c = [B + "/llama-perplexity", "-m", M + "/" + p["model"], "-f", txt, "-fa", "on", "-c", "16384", "-b", "512", "--chunks", str(C[m].get("kld_chunks", 1)), "-t", str(min(16, os.cpu_count())), "--kl-divergence-base", ref]
    def run(tag, x, env):
        q = os.path.dirname(next(iter(glob.glob(W + "/bins_cpu/**/llama-perplexity", recursive=True)), B + "/x")) if tag == "cpu" else B
        r = subprocess.run([q + "/llama-perplexity"] + c[1:] + x, capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=q, **env)); t = r.stdout + r.stderr; open(f"{O}/kld_{m}_{tag}.log", "w").write(t[-100000:]); return r.returncode, t
    if a.refdir and os.path.exists(ref + ".ok"): log("kld", m, "reference of the run before")
    else:
        rc, _ = run("cpu", ["-ub", "512", "-dev", "none", "-ngl", "0"] + (["--no-repack"] if RAM < 48 else []), {}); log("kld", m, "reference rc", rc); a.refdir and rc == 0 and open(ref + ".ok", "w").close()   # a small machine: no second copy of the weights in RAM
    for n, ub in C[m]["kld"][G]:
        rc, t = run(f"{n}_{ub}", ["-ub", str(ub), "-ngl", "99", "--kl-divergence"] + C[m].get("kld_args", []), dict(p[G]["env"], **e[n])); q = lambda s: float((re.findall(s, t) or ["nan"])[-1])
        R[f"{n} {ub}"] = {"rc": rc, "mean": q(r"Mean\s+KLD:\s*(-?[\d.]+)"), "max": q(r"Maximum KLD:\s*([\d.]+)"), "top1": q(r"Same top p:\s*([\d.]+)"), "mark": C.get("bits_mark", "") in t}; log("kld", m, n, ub, R[f"{n} {ub}"])
    json.dump(R, open(f"{O}/kld_{m}.json", "w")); not a.refdir and os.path.exists(ref) and os.remove(ref)


def judge(m, rows, logs, K, bitres, gfx, rounds, N):
    """rows of qbench, logs {(arm, round): text}, KLD table or None, bits.json or None -> (verdict, lines)"""
    c = C[m]; A = ["S", N, "S2"]; void, bad, L, best = [], [], [], []; d = collections.defaultdict(list); txt = {}; free = collections.defaultdict(list)
    for x in rows:
        if x.get("arm") in c["judge"] and x["arm"] != N: continue
        if x.get("status") == "ok" and "scen" in x: d[x["scen"], x["arm"]].append(x["tim"]); txt[x["arm"], x["scen"], x["round"], x.get("turn")] = x["sha"]
        elif x.get("status") == "peak": free[x["arm"]].append(x.get("free_min_mib"))
        else: void.append("row " + str({k: v for k, v in x.items() if k != "text"})[:160])
    for s in SCEN:
        for n in A:
            if len(d[s, n]) < rounds * (TURNS if s == "chat" else 1): void.append(f"{s} {n}: {len(d[s, n])} results")
    if N in c["mark"]:
        for k in A:
            got = [c["mark"][N] in t for (x, _), t in logs.items() if x == k]
            if got != [k == N] * rounds: void.append(f"log mark of {N} in {k}: {got}")
    if void: return "VOID " + "; ".join(void[:6]), L
    step = lambda s, n: sum(t["predicted_ms"] for t in d[s, n]) / max(1, sum(t["predicted_n"] - (t.get("draft_n_accepted") or 0) for t in d[s, n])); pp = lambda s, n: st.median(t["prompt_per_second"] for t in d[s, n])
    for s, f, up in (("d0", step, 0), ("d16k", step, 0), ("pp8k", pp, 1), ("d16k", pp, 1)):
        q = {n: f(s, n) for n in A}; z = (q["S"] + q["S2"]) / 2; aa = abs(q["S2"] / q["S"] - 1); r = {n: (q[n] / z if up else z / q[n]) for n in A}
        L.append("| %s | %s | %s | %.1f%% |" % (s + (" prompt, tok/s" if up else ", ms per step"), " | ".join("%.2f" % q[n] for n in A), " | ".join("%.3fx" % r[n] for n in A if n not in ("S", "S2")), 100 * aa))
        if not up and aa > (0.01 if s == "chat" else 0.02): void.append("%s: today against itself %.1f%%" % (s, 100 * aa))
        key = s + (" prompt" if up else ""); want, x = c["gain"][N]
        if key in want: best.append((r[N], aa))
        if r[N] < 0.99 - aa: bad.append("%s %.3fx" % (key, r[N]))
    if not any(q >= x and q - 1 > aa for q, aa in best): bad.append("gain %s, wanted %.2fx" % (", ".join("%.3fx" % q for q, _ in best), x))
    fr = {n: min([x for x in v if x is not None] or [0]) for n, v in free.items()}; L.append("lowest free MiB " + json.dumps(fr))
    if fr.get(N, 0) < min(256, fr.get("S", 0), fr.get("S2", 0)): bad.append("free memory %s" % fr)
    keys = [k[1:] for k in txt if k[0] == "S"]
    for x, y, on in c["same_text"]:
        if y != N: continue
        ks = [k for k in keys if txt["S", *k] == txt["S2", *k]]; e = sum(txt[x, *k] == txt[y, *k] for k in ks); L.append(f"same text {x} / {y}: {e} of {len(ks)} (S / S2: {len(ks)} of {len(keys)})")
        if gfx in on and e < len(ks): bad.append(f"{y} writes other texts than {x}: {e} of {len(ks)}")
    if c["kld"].get(gfx):
        if not K or any(v["rc"] or v["mean"] != v["mean"] for v in K.values()): bad.append("KLD missing")
        else:
            L.append("KLD " + json.dumps(K))
            for u in sorted({q for a, q in c["kld"][gfx] if a == N}):   # row 848: also at most 1.10 x the kernel of today at the same step
                b, p, n = K["S %d" % u], K["S 512"], K[N + " %d" % u]
                if n["mean"] > 1.10 * max(b["mean"], p["mean"]) or n["mean"] > 1.10 * b["mean"] or n["top1"] < min(b["top1"], p["top1"]) - 0.3: bad.append("KLD %d" % u)
    return ("VOID " + "; ".join(void) if void else "FAIL " + "; ".join(bad) if bad else "PASS"), L


def report():
    V = []; T = ["# %s on %s: switches of the published package" % (C["row"], G)]; ok = True; J = lambda p: json.load(open(p)) if os.path.exists(p) else None
    for m in only:
        if not os.path.exists(f"{O}/{m}/rows.jsonl"): T.append(f"{m}: NOT RUN"); V.append((m, "VOID not run", "")); ok = False; continue
        rows = [json.loads(x) for x in open(f"{O}/{m}/rows.jsonl")]; logs = {}
        for n, _ in C[m]["arms"]:
            for r in range(a.rounds):
                p = f"{O}/{m}/srv_{n}_r{r}.log"; logs[n, r] = open(p, errors="replace").read() if os.path.exists(p) else ""
        for N in C[m]["judge"]:
            v, L = judge(m, rows, logs, J(f"{O}/kld_{m}.json"), None, G, a.rounds, N); ok &= v == "PASS"; V.append((m + " " + N, v, next((x.split("|")[-3].strip() for x in L if x.startswith("| d16k, ms")), "")))
            T += ["", f"**{m} {N}: {v}**", "", f"| | S | {N} | S2 | {N} / today | S / S2 |", "|---|---|---|---|---|---|"] + L
    k = "VOID" if any(v.startswith("VOID") for _, v, _ in V) else "REGRESSION" if any(v.startswith("FAIL") for _, v, _ in V) else "CONFIRMED"   # the words announce.py knows; REGRESSION = a limit was missed
    json.dump({"verdict": k, "why": "; ".join(f"{m} {v}, after 16K {x}" for m, v, x in V)}, open(O + "/verdict.json", "w"))
    open(O + "/SUMMARY.md", "w").write("\n".join(T) + "\n"); print("\n".join(T)); return ok


def selftest():
    """made-up results with a known answer, one per limit"""
    good = n_all = 0
    def fake(m, N, late=1.05, pp=1.0, noise=0.0, text=True, mark=True, kl=0.01, new=1.0, free=9000, drop=False):
        rows, logs = [], {}
        for n, _ in C[m]["arms"]:
            for r in range(3):
                logs[n, r] = C[m]["mark"].get(n, "") if mark else ""
                for s in SCEN:
                    if drop and n == N and s == "d16k" and r == 2: rows.append({"status": "req_error", "arm": n, "scen": s}); continue
                    for t in range(TURNS if s == "chat" else 1):
                        ms = {"d0": 30, "d16k": 47, "chat": 31, "pp8k": 15}[s] * (1 + noise if n == "S2" else 1) / (late if n == N and s == "d16k" else new if n == N else 1)
                        rows.append({"status": "ok", "arm": n, "round": r, "scen": s, "turn": t, "sha": "a%d%d" % (r, t) if text or n != N else "x", "tim": {"predicted_ms": ms * 100, "predicted_n": 200, "draft_n_accepted": 100, "prompt_per_second": 1000 * (pp if n == N else 1)}})
                rows.append({"status": "peak", "arm": n, "round": r, "free_min_mib": free if n == N else 9000})
        k = lambda x: {"rc": 0, "mean": x, "max": 1 + x, "top1": 97.0}
        return judge(m, rows, logs, {"S 3": k(0.0100), "S 4": k(0.0100), "S 512": k(0.0105), N + " 3": k(0.0100), N + " 4": k(kl)} if G == "gfx1201" else {"S 3": k(0.0100), "S 512": k(0.0105), N + " 3": k(kl)}, None, G, 3, N)[0]
    for m in only:
        for N in C[m]["judge"]:
            up = dict(late=1.0, pp=1.05) if "prompt" in C[m]["gain"][N][0][0] else {}
            cases = [("faster", {}, "PASS"), ("0.5% only", dict(late=1.005, pp=1.005) if not up else dict(pp=1.005), "FAIL"), ("noise 1.3%", dict(noise=0.013), "VOID"), ("noise 0.6%", dict(noise=0.006), "PASS"), ("new text slower", dict(new=0.95), "FAIL"), ("prompt slower", dict(pp=0.9), "FAIL"), ("200 MiB free", dict(free=200), "FAIL"), ("request lost", dict(drop=True), "VOID")]
            if N in C[m]["mark"]: cases.append(("no log mark", dict(mark=False), "VOID"))
            if any(G in x[2] and x[1] == N for x in C[m]["same_text"]): cases.append(("other text", dict(text=False), "FAIL"))
            if C[m]["kld"].get(G): cases.append(("worse KLD", dict(kl=0.02), "FAIL"))
            for name, kw, want in cases:
                got = fake(m, N, **{**up, **kw}); ok = got.startswith(want); good += ok; n_all += 1; print("ok " if ok else "BAD", m, N, name, "->", got[:110])
    print(good, "of", n_all); return good == n_all


if __name__ == "__main__":
    if a.selftest: sys.exit(not selftest())
    ph = a.phases.split(",")
    if "get" in ph: get()
    if "bits" in ph: bits()
    for m in only:
        if "bench" in ph: bench(m)
        if "kld" in ph: kld(m)
    sys.exit(not report() if "judge" in ph else 0)
