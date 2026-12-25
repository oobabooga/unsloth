#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""reppkg.py WORK: prompt speed of the published ROCm package b13656-mix-4a00bd3 (pin) against b13656-mix-852f67f (x; x2 = x again, noise) on gfx1151. MODELS=a,b FROM=0 TO=3: rounds FROM to TO-1 of these models; rows of earlier calls are kept.
One server start per arm and round: first x and x2 (same against same), then the new package, later rounds in other orders. The first long prompt after a start is not counted.
A round gives one number per cell: pin / mean(x, x2), as speed. Limit: 1 percent slower. On the mean with its 95 percent range: PASS = lower end at least 0.990; FAIL = upper end below 0.990; OPEN = neither.
MODELS=none: download and unpack only, so that nothing loads files while a speed is measured."""
import concurrent.futures as cf, json, os, statistics as st, tarfile, traceback
import fix6 as F
O, W, V, rows, void, log = F.O, F.W, F.V, F.rows, F.void, F.log; ALL = tuple(os.environ.get("FILES", "g26,mg30,ink,q38").split(",")); MODELS = [m for m in os.environ.get("MODELS", "none").split(",") if m in F.M]; A, B = int(os.environ.get("FROM", "0")), int(os.environ.get("TO", "3"))
T95 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36}; ORD = [("x", "x2", "pin"), ("pin", "x2", "x"), ("x2", "pin", "x"), ("x", "pin", "x2"), ("pin", "x", "x2"), ("x2", "x", "pin")]


def rng(v): m = st.mean(v); h = T95.get(len(v), 2.3) * st.stdev(v) / len(v) ** 0.5; return m, m - h, m + h


def table():
    S = []; w = lambda z: 1000 * max(1, z["dn"] - z["da"]) / z["dms"]; p = lambda z: 1000 * z["n"] / z["ms"]  # noqa: E731
    for m in ALL:
        C = {(z["cell"], z["round"], z["arm"]): z for z in rows if z["m"] == m}
        for s, nm, f in (("pp8k", "8K prompt, tok/s", p), ("pp16k", "16K prompt, tok/s", p), ("pp32k", "32K prompt, tok/s", p), ("pp8k", "writing after 8K, steps/s", w)) + ((("pp32k", "writing after 32K, steps/s", w),) if m == "mg30" else ()):
            R = [r for r in range(9) if all((s, r, a) in C for a in ("x", "pin", "x2"))]
            if len(R) < 2: continue
            v = {a: [f(C[(s, r, a)]) for r in R] for a in ("x", "pin", "x2")}; q = [b / ((a + c) / 2) for a, b, c in zip(v["x"], v["pin"], v["x2"])]; g, lo, hi = rng(q); n0, nl, nh = rng([c / a for a, c in zip(v["x"], v["x2"])])
            S.append("| %s | %s | %.1f | %.1f | %+.2f%% (%+.2f to %+.2f) | %+.2f%% (%+.2f to %+.2f) | %d | %s |" % (m, nm, st.mean(v["x"] + v["x2"]), st.mean(v["pin"]), 100 * (g - 1), 100 * (lo - 1), 100 * (hi - 1), 100 * (n0 - 1), 100 * (nl - 1), 100 * (nh - 1), len(R), "PASS" if lo >= 0.99 else "FAIL" if hi < 0.99 else "OPEN"))
        if C: S.append("| %s | drafts accepted / proposed, all counted requests | x %s, x2 %s | %s | | | | |" % ((m,) + tuple("%d / %d" % (sum(z["da"] for k, z in C.items() if k[2] == a), sum(z.get("dp", 0) for k, z in C.items() if k[2] == a)) for a in ("x", "x2", "pin"))))
    open(O + "/SUMMARY.md", "w").write("\n".join(["# Published packages on gfx1151 ROCm: x = b13656-mix-852f67f, pin = b13656-mix-4a00bd3, x2 = x again", "void: %s" % void, "", "| model | cell | x, x2 | pin | change (95 percent range) | x2 against x | rounds | verdict |", "|" + "---|" * 8] + S) + "\n"); print(open(O + "/SUMMARY.md").read(), flush=True)


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]
    if os.path.exists(O + "/rows.json"): rows.extend(json.load(open(O + "/rows.json"))); void.extend(json.load(open(O + "/void.json")))
    L = F.F + [(F.HF + u + n, n, s) for m in ALL for u, n, s in F.M[m]]
    with cf.ThreadPoolExecutor(5) as e: R = list(e.map(lambda f: V.fetch(f[0], F.P(f[1]), f[2]), L))
    [log(*x) for x in R if not x[1].startswith("have")]
    if not all(x[0] for x in R): void.append("download"); return
    bins = {}
    for a, f in (("x", "b.tgz"), ("pin", "n.tgz")):
        d = bins[a] = os.path.join(W, "bins", a)
        if not os.path.exists(d + "/llama-server"): tarfile.open(F.P(f)).extractall(d)
    if open(bins["x"] + "/libggml-hip.so", "rb").read() == open(bins["pin"] + "/libggml-hip.so", "rb").read(): void.append("both packages hold the same library"); return
    bins["x2"] = bins["x"]
    for r in range(A, B):   # round by round over the models of this call
        for m in MODELS:
            for a in ORD[r % len(ORD)]: F.start(bins, m, a, r)
            json.dump(rows, open(O + "/rows.json", "w")); json.dump(void, open(O + "/void.json", "w"))


if __name__ == "__main__":
    try: main()
    except Exception: void.append("crash"); log(traceback.format_exc()[-1500:])  # noqa: BLE001
    json.dump(rows, open(O + "/rows.json", "w")); json.dump(void, open(O + "/void.json", "w")); table()
