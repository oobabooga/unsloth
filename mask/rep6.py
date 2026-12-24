#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""rep6.py: repeat of fix6.py with enough starts to tell 1% apart, for the two open points of the first run (12-23, two starts per arm): Inkling 2 prompts were 0.9 to 2.1% slower with the patch in
all four pairs, and one of two starts of Qwen3.8-27B wrote 5% slower. x = published b13656-mix-d67e382 rebuilt, pin = the same with pin.patch, x2 = x again (noise). Six rounds, every order of the three once.
A round gives one number per cell: pin / mean(x, x2). Limits, fixed before the run, on the mean of six rounds with its 95% range:
  prompts  8K and 32K of both models: slower = mean below 0.995 and the whole range below 1; fine = mean at least 0.995 and range not below 0.990; else undecided
  writing  ms per step, new text and after 8K: slower = mean above 1.005 and the whole range above 1; fine = mean at most 1.005 and range not above 1.010; else undecided
  noise    x2 / x the same way; a cell whose x2 / x range lies outside 0.990 to 1.010 is undecided
  replies  and log probabilities of all three arms equal in every request
  R9700    a session there is worth it when 32K prompts of one model gain at least 0.5% and the range lies above 1, with no cell slower
Three more traced starts of Inkling 2 per arm: time of its attention kernel."""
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
    d = os.path.join(W, "bins", "r15"); tarfile.open(F.P("b.tgz")).extractall(d); bins = {"r15": d}
    if F.DRY: bins["x"] = bins["pin"] = d
    else: F.build(bins)
    if "x" not in bins or "pin" not in bins: return
    bins["x2"] = bins["x"]; S = []; bad = []; gain = []; K = {}
    for m in MODELS:
        for f in fm[m]: log(*f.result())
        if not all(f.result()[0] for f in fm[m]): void.append("download " + m); continue
        for r, o in zip(range(ROUNDS), itertools.cycle(sorted(itertools.permutations(("x", "pin", "x2")), key=lambda p: (p.index("pin"), p)))):
            for a in o: F.start(bins, m, a, r)
        json.dump(rows, open(O + "/rows.json", "w")); C = {(z["cell"], z["round"], z["arm"]): z for z in rows if z["m"] == m and not z["trace"]}
        for s, nm, f, up in (("pp8k", "8K prompts, tok/s", lambda z: z["n"] / z["ms"] * 1000, 1), ("pp32k", "32K prompts, tok/s", lambda z: z["n"] / z["ms"] * 1000, 1), ("new", "writing new text, ms per step", lambda z: z["dms"] / max(1, z["dn"] - z["da"]), -1), ("pp8k", "writing after 8K, ms per step", lambda z: z["dms"] / max(1, z["dn"] - z["da"]), -1)):
            try: v = {a: [f(C[(s, r, a)]) for r in range(ROUNDS)] for a in ("x", "pin", "x2")}
            except KeyError: void.append("%s %s: a start is missing" % (m, s)); continue
            q = [p / ((x + y) / 2) for x, p, y in zip(v["x"], v["pin"], v["x2"])]; g, lo, hi = rng(q); n0, nl, nh = rng([y / x for x, y in zip(v["x"], v["x2"])]); lim = 0.005
            noisy = nl < 0.99 or nh > 1.01; slow = (g < 1 - lim and hi < 1) if up > 0 else (g > 1 + lim and lo > 1); fine = (g >= 1 - lim and lo >= 0.99) if up > 0 else (g <= 1 + lim and hi <= 1.01)
            w = "UNDECIDED (noise)" if noisy else "SLOWER" if slow else "fine" if fine else "UNDECIDED"; (w == "fine") or bad.append("%s %s: %s" % (m, nm, w)); s == "pp32k" and up > 0 and not noisy and g >= 1.005 and lo > 1 and gain.append(m)
            S.append("| %s | %s | %.1f | %.1f | %.4f (%.4f to %.4f) | %.4f (%.4f to %.4f) | %s | %s |" % (m, nm, st.mean(v["x"] + v["x2"]), st.mean(v["pin"]), g, lo, hi, n0, nl, nh, " ".join("%.3f" % z for z in q), w))
        k = [z for z in C if z[2] == "x"]; same = sum(C[z]["lp"] == C.get(z[:2] + (a,), {}).get("lp") for z in k for a in ("pin", "x2")); S.append("| %s | replies and log probabilities equal | | | %d of %d | | | %s |" % (m, same, 2 * len(k), "fine" if k and same == 2 * len(k) else "DIFFERENT"))
        if not k or same != 2 * len(k): bad.append("%s: replies" % m)
        if m == "ink":
            for r in range(3):
                for a in ("x", "pin")[::1 if r % 2 == 0 else -1]:
                    tr = "%s/trace_%s_%s%d.json" % (W, m, a, r); F.start(bins, m, a, 0, tr)
                    try: K.setdefault(a, []).append(sum(v[1] for n, v in F.kern(tr).items() if n.startswith("flash_attn_ext_f16<")))
                    except Exception: void.append("kernel table"); log(traceback.format_exc()[-600:])  # noqa: BLE001
        [os.remove(F.P(n)) for _, n, _ in F.M[m] if os.path.exists(F.P(n))]
    L = ["# Repeat on gfx1151 ROCm, %d rounds: x = published b13656-mix-d67e382 rebuilt, pin = the same with pin.patch, x2 = x again" % ROUNDS, "void: %s" % void, "not fine: %s" % bad, "R9700 session: %s" % ("worth it, " + ", ".join(gain) if gain and not any("SLOWER" in b or "replies" in b for b in bad) else "no"), "",
         "| model | cell | x, x2 | pin | pin / x (95% range) | noise x2 / x | rounds | verdict |".replace("95%", "95 percent"), "|" + "---|" * 8] + S + ["", "Inkling 2, matrix attention kernels, ms per 32K prompt: " + "; ".join("%s %s" % (a, " / ".join("%.0f" % z for z in v)) for a, v in K.items())]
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
