#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""rep637.py WORK: does Qwen4 write slower on gfx1151 with the prompt kernels of row 637 on? The released package b13656-mix-d67e382 as it is, no build. Arms x, k (switches on), x2 = x again, 9 starts each, order rotated.
The first run (3 starts) gave 1.012 after 8K against a limit of 1.010, with starts of one arm 2% apart. Rule, fixed before this run, on medians of 9 starts, k against x and x2 together:
  PASS        new text and after 8K both at most 1.010
  FAIL        one of them above 1.010 and |x2 / x - 1| of that cell at most 0.005
  UNDECIDED   otherwise"""
import json, os, statistics as st, tarfile, concurrent.futures as cf
import run637 as R
O = R.O; N9 = int(os.environ.get("ROUNDS", "9")); step = lambda z: z["dms"] / max(1, z["dn"] - z["da"])


def main():
    [os.makedirs(os.path.join(R.W, x), exist_ok=True) for x in ("out", "m", "bins")]
    with cf.ThreadPoolExecutor(3) as e: G = list(e.map(lambda f: R.V.fetch(f[0], R.P(f[1]), f[2]), [R.F[0]] + [(R.HF + n, n, s) for n, s in R.GGUF]))
    if not all(x[0] for x in G): R.void.append("download"); return
    d = os.path.join(R.W, "bins", "rel"); tarfile.open(R.P("b.tgz")).extractall(d)
    exe = [p for p, _, f in os.walk(d) if "llama-server" in f]
    if not exe: R.void.append("no llama-server in the package"); return
    bins = {"rel": exe[0], "x": exe[0]}; A = ("x", "k", "x2")
    for r in range(N9):
        for a in A[r % 3:] + A[:r % 3]: R.start(bins, a, r, ["new", "pp8k"])
        json.dump(R.rows, open(O + "/rows.json", "w"))
    L = ["| cell | x | k | x2 | k / (x, x2) | x2 / x |", "|---|---|---|---|---|---|"]; ok, sure = [], []
    for s, nm, f in (("new", "writing, new text, ms per step", step), ("pp8k", "writing after 8K, ms per step", step), ("pp8k", "8K prompt, tok/s", lambda z: z["n"] / z["ms"] * 1000)):
        v = {a: [f(z) for z in R.rows if z["arm"] == a and z["cell"] == s] for a in A}
        if any(len(q) != N9 for q in v.values()): R.void.append("cell " + nm); continue
        m = {a: st.median(q) for a, q in v.items()}; k = 2 * m["k"] / (m["x"] + m["x2"]); aa = m["x2"] / m["x"]; L.append("| %s | " % nm + " | ".join("%.2f (%.2f to %.2f)" % (m[a], min(v[a]), max(v[a])) for a in A) + " | %.4f | %.4f |" % (k, aa))
        if "writing" in nm: ok.append(k <= 1.01); sure.append(k <= 1.01 or abs(aa - 1) <= 0.005)
    T = {(z["cell"], z["round"], z["arm"]): z["text"] for z in R.rows}; q = [z for z in T if z[2] == "x"]; L.append("- texts equal x: k %d, x2 %d of %d" % (sum(T[z] == T.get(z[:2] + ("k",)) for z in q), sum(T[z] == T.get(z[:2] + ("x2",)) for z in q), len(q)))
    L.append("- verdict: " + ("no result" if R.void else "PASS" if all(ok) else "FAIL" if not all(sure[i] is False for i in range(len(ok)) if not ok[i]) else "UNDECIDED")); return L


if __name__ == "__main__":
    L = None
    try: L = main()
    finally:
        t = "\n".join(["# Row 637, writing speed of Qwen4 on gfx1151 with the published prompt kernels on, released package", "void: %s" % R.void, ""] + (L or ["no table"])); open(O + "/SUMMARY.md", "w").write(t + "\n"); print(t, flush=True)
