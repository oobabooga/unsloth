#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""rep912.py: prompt and writing speed of llama.cpp pull request 912 (masked values stay out of the flash attention result on RDNA3) on gfx1151 ROCm.
x = published b13656-mix-852f67f source, rebuilt; pin = the same with the kernel change of pull request 912; x2 = x again (noise). Every order of the three arms in turn, one server start per arm and round.
A round gives one number per cell: pin / mean(x, x2), as speed. Limit, fixed before the run: at most 1 percent slower in every cell. On the mean with its 95 percent range:
  PASS = lower end at least 0.990; FAIL = upper end below 0.990; OPEN = neither (range printed). A cell whose x2 / x range leaves 0.990 to 1.010 is marked noisy.
Replies may differ: the change is about rounding. Traced starts at the end: time of the attention kernels per 32K prompt."""
import concurrent.futures as cf, itertools, json, os, statistics as st, tarfile, traceback
import fix6 as F
O, W, V, rows, void, log = F.O, F.W, F.V, F.rows, F.void, F.log; MODELS = os.environ.get("MODELS", "ink,q38").split(","); ROUNDS = int(os.environ.get("ROUNDS", "6")); T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36}


def rng(v): m = st.mean(v); h = T95.get(len(v), 2.3) * st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else 9; return m, m - h, m + h


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]; FL = [f for f in F.F if f[1] != "a.tgz"]
    dl = lambda f: V.fetch(f[0], F.P(f[1]), f[2]); ex = cf.ThreadPoolExecutor(4); fm = {m: [ex.submit(dl, (F.HF + u + n, n, s)) for u, n, s in F.M[m]] for m in MODELS}
    with cf.ThreadPoolExecutor(3) as e2: R = list(e2.map(dl, FL))
    [log(*x) for x in R]
    if not all(x[0] for x in R): void.append("download"); return
    d = os.path.join(W, "bins", "r15"); tarfile.open(F.P("b.tgz")).extractall(d); bins = {"r15": d}; log("published package made with the same compiler:", F.CLANG in open(d + "/libggml-hip.so", "rb").read())
    if F.DRY: bins["x"] = bins["pin"] = d
    else: F.build(bins)
    if "x" not in bins or "pin" not in bins: return
    bins["x2"] = bins["x"]; S = []; bad = []; K = {}
    for m in MODELS:
        for f in fm[m]: log(*f.result())
        if not all(f.result()[0] for f in fm[m]): void.append("download " + m); continue
        for r, o in zip(range(ROUNDS), itertools.cycle(sorted(itertools.permutations(("x", "pin", "x2")), key=lambda p: (p.index("pin"), p)))):
            for a in o: F.start(bins, m, a, r)
        json.dump(rows, open(O + "/rows.json", "w")); C = {(z["cell"], z["round"], z["arm"]): z for z in rows if z["m"] == m and not z["trace"]}
        w = lambda z: 1000 * max(1, z["dn"] - z["da"]) / z["dms"]; p = lambda z: 1000 * z["n"] / z["ms"]  # noqa: E731
        for s, nm, f in (("pp8k", "8K prompt, tok/s", p), ("pp32k", "32K prompt, tok/s", p), ("new", "writing new text, steps/s", w), ("pp8k", "writing after 8K, steps/s", w), ("pp32k", "writing after 32K, steps/s", w)):
            RR = [r for r in range(ROUNDS) if all((s, r, a) in C for a in ("x", "pin", "x2"))]
            if len(RR) < 3: void.append("%s %s: starts are missing" % (m, s)); continue
            v = {a: [f(C[(s, r, a)]) for r in RR] for a in ("x", "pin", "x2")}; q = [p1 / ((x + y) / 2) for x, p1, y in zip(v["x"], v["pin"], v["x2"])]; g, lo, hi = rng(q); n0, nl, nh = rng([y / x for x, y in zip(v["x"], v["x2"])])
            t = ("PASS" if lo >= 0.99 else "FAIL" if hi < 0.99 else "OPEN") + (", noisy" if nl < 0.99 or nh > 1.01 else ""); t.startswith("PASS") or bad.append("%s %s: %s" % (m, nm, t))
            S.append("| %s | %s | %.1f | %.1f | %.4f (%.4f to %.4f) | %.4f (%.4f to %.4f) | %s | %s |" % (m, nm, st.mean(v["x"] + v["x2"]), st.mean(v["pin"]), g, lo, hi, n0, nl, nh, " ".join("%.3f" % z for z in q), t))
        k = [z for z in C if z[2] == "x"]; eq = lambda a: sum(C[z]["lp"] == C.get(z[:2] + (a,), {}).get("lp") for z in k); S.append("| %s | replies and log probabilities equal to x: x2 %d of %d, pin %d of %d | | | | | | %s |" % (m, eq("x2"), len(k), eq("pin"), len(k), "x repeats" if eq("x2") == len(k) else "x DOES NOT REPEAT"))
        if 1:
            for r in range(int(os.environ.get("TRACED", "3"))):
                for a in ("x", "pin")[::1 if r % 2 == 0 else -1]:
                    tr = "%s/trace_%s_%s%d.json" % (W, m, a, r); F.start(bins, m, a, 0, tr)
                    try: K.setdefault(m, {}).setdefault(a, []).append(sum(v[1] for n, v in F.kern(tr).items() if "flash_attn" in n))
                    except Exception: void.append("kernel table"); log(traceback.format_exc()[-600:])  # noqa: BLE001
        [os.remove(F.P(n)) for _, n, _ in F.M[m] if os.path.exists(F.P(n))]
    L = ["# llama.cpp pull request 912 on gfx1151 ROCm, %d rounds: x = published b13656-mix-852f67f rebuilt, pin = the same with the pull request, x2 = x again" % ROUNDS, "void: %s" % void, "not passed: %s" % bad, "",
         "| model | cell | x, x2 | pin | pin / x (95 percent range) | noise x2 / x | rounds | verdict |", "|" + "---|" * 8] + S + [""] + ["%s, attention kernels, ms per 32K prompt: " % m + "; ".join("%s %s" % (a, " / ".join("%.0f" % z for z in v)) for a, v in q.items()) + ("; pin / x %.4f" % (st.median(q["pin"]) / st.median(q["x"])) if q.get("x") and q.get("pin") else "") for m, q in K.items()]
    open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)


if __name__ == "__main__":
    if F.DRY:   # stand-in: noise of 0.2%, and the patch 1.4% slower in Inkling 2 prompts with DRY=slow
        import random
        random.seed(5); real = F.start
        def start(bins, m, arm, r, trace=None):
            n = len(rows); real(bins, m, arm, r, trace)
            for z in rows[n:]: k = random.gauss(1, 0.002) * (1.014 if F.DRY == "slow" and arm == "pin" and m == "ink" else 0.993 if F.DRY == "gain" and arm == "pin" else 1); z["ms"] *= k; z["dms"] = z["dms"] * random.gauss(1, 0.002)
        F.start = start
    try: main()
    except Exception: void.append("crash"); log(traceback.format_exc()[-1500:])  # noqa: BLE001
    finally:
        if not os.path.exists(O + "/SUMMARY.md"): open(O + "/SUMMARY.md", "w").write("void: %s\n" % (void or ["no result"]))
