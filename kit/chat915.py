#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""chat915.py WORK CTX FIRST LAST | judge FILE... : accuracy of Gemma-4-26B on gfx1151 with the public llama.cpp pull request 915, chat text. Rule: LIMIT.txt."""
import concurrent.futures as cf, glob, json, os, random, statistics as st, subprocess, sys, tarfile, time, traceback
H = os.path.dirname(os.path.abspath(__file__)); ARMS = (("x", "x", 1120), ("pin", "pin", 1120), ("c512", "x", 512), ("c896", "x", 896)); NP, ND = int(os.environ.get("KLM_NP", 2048)), int(os.environ.get("KLM_ND", 256))


def text(D, T, k):
    """text number k (0 to 23) with room for T tokens: chats, then the passage behind \\x01"""
    w = open(H + "/wiki.txt", encoding="utf-8").read(); u, e, m = "<|turn>user\n", "<turn|>\n", "<|turn>model\n"; S = len(w) // 24; z = (w + w)[(k + 1) * S:]; n = T * 6
    fill = "".join("%sSummarise this text in three paragraphs.\n\n%s%s%s%s%s" % (u, z[i:i + 5000], e, m, z[i + 5000:i + 9000], e) for i in range(0, n, 9000)); assert len(fill) > T * 5
    f = "%s/t%d_%02d.txt" % (D, T, k); open(f, "w", encoding="utf-8").write(fill + "\x01" + "%sWrite the next part of this encyclopedia.%s%s%s" % (u, e, m, w[k * S:k * S + 14000])); open(f + ".plan", "w").write("%d %s 1\n" % (T, f)); return f


def judge(F):
    X = {}
    for f in F:
        for l in open(f):
            q = l.split()
            if len(q) == 11 and q[0] == "P": X.setdefault((int(q[2]), int(q[5]), q[1], os.path.basename(q[3])), []).append((float(q[7]), float(q[10]) - float(q[9]), int(q[8])))
    bad, ident, B = [], [], []
    for T in sorted({k[0] for k in X}):
        for d, nm, n in ((0, "prompt", NP), (1, "one by one", ND)):
            t = sorted({k[3] for k in X if k[0] == T and k[1] == d}); t = [z for z in t if all(len(X.get((T, d, a[0], z), [])) == n for a in ARMS)]; v = {(a[0], i): [st.mean(r[i] for r in X[T, d, a[0], z]) for z in t] for a in ARMS for i in (0, 1, 2)}
            if len(t) < 2: print(T, nm, "only %d texts" % len(t)); continue
            print("\ncontext %d, %s, %d texts: KL to the CPU %s | same top token %s" % (T, nm, len(t), ", ".join("%s %.5f" % (a[0], st.mean(v[a[0], 0])) for a in ARMS), ", ".join("%s %.2f%%" % (a[0], 100 * st.mean(v[a[0], 2])) for a in ARMS)))
            if d == 0 and st.mean(v["x", 0]) > .15: bad.append("text unsuitable at %d" % T)
            for i, q in ((0, "KL"), (1, "NLL")):
                D = {a: [x - y for x, y in zip(v[a, i], v["x", i])] for a in ("pin", "c512", "c896")}; R = st.mean(abs(x) for a in ("c512", "c896") for x in D[a]); lm, lu = max(.001, R / 2), max(.003, R); ident.append(all(x == 0 for x in D["pin"]))
                for a, df in D.items():
                    r = random.Random(1); b = sorted(st.mean(r.choices(df, k=len(df))) for _ in range(20000)); lo, hi, mu = b[499], b[19499], st.mean(df); w = "FAIL" if lo > lm else "PASS" if mu <= lm and hi <= lu else "NOT PROVEN"; a == "pin" and B.append(w)
                    print("  %-4s %-4s against x: %+.5f (%+.5f to %+.5f), larger in %d of %d, rounding R %.5f, limits %.5f / %.5f: %s" % (q, a, mu, lo, hi, sum(x > 0 for x in df), len(df), R, lm, lu, w))
    if ident and all(ident): bad.append("pin and x are equal: the changed kernel did not run")
    print("\nCHAT915 VERDICT:", "VOID %s" % bad if bad else "FAIL" if "FAIL" in B else "NOT PROVEN" if "NOT PROVEN" in B else "PASS", "| cells: %s" % B)


def main():
    import fix6 as F
    O, W, V, void, log = F.O, F.W, F.V, F.void, F.log; C, a0, a1 = map(int, sys.argv[2:5]); t0 = time.time(); [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins", "t")]
    L = [f for f in F.F if f[1] != "a.tgz"] + [(F.HF + u + n, n, s) for u, n, s in F.M["g26"][:1]]
    with cf.ThreadPoolExecutor(5) as e: R = list(e.map(lambda f: V.fetch(f[0], F.P(f[1]), f[2]), L))
    [log(*x) for x in R]; assert all(x[0] for x in R), "download"; d = os.path.join(W, "bins", "r15"); tarfile.open(F.P("b.tgz")).extractall(d); bins = {"r15": d}; F.build(bins); assert not void, void
    S = glob.glob(W + "/src/*/include/llama.h")[0][:-16]; M = F.P("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"); ref = W + "/ref.bin"
    for b in ("x", "pin"): r = subprocess.run(["g++", "-O2", "-std=c++17", H + "/klm.cpp", "-I" + S + "/include", "-I" + S + "/ggml/include", "-L" + bins[b], "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-Wl,-rpath-link," + bins[b], "-o", bins[b] + "/klm"], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-1500:]
    out = open(O + "/chat_%d_%d.txt" % (C, a0), "w")
    def go(b, mode, f, ub, tag, cpu):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(F.PL["g26"]["env"], LD_LIBRARY_PATH=bins[b], KLM_TH="16"); cpu and e.update(KLM_CPU="1"); r = subprocess.run([bins[b] + "/klm", mode, M, f + ".plan", ref, "1", str(ub), tag], capture_output=True, text=True, errors="replace", env=e, timeout=1800); assert r.returncode == 0 and "DONE" in r.stdout, r.stderr[-900:]; log(tag, os.path.basename(f), [l for l in r.stderr.splitlines() if l.startswith("KLM")][-1:]); return r.stdout
    for k in range(a0, a1 + 1):
        if time.time() - t0 > 150 * 60: log("no time for text", k); break
        f = text(W + "/t", C, k); go("x", "ref", f, 512, "ref", True)
        for a, b, ub in ARMS: out.write("".join(l + "\n" for l in go(b, "arm", f, ub, a, False).splitlines() if l.startswith("P "))); out.flush()
        os.remove(ref)
    out.close(); judge([out.name])


if __name__ == "__main__":
    if sys.argv[1] == "judge": judge(sys.argv[2:]); sys.exit()
    import fix6 as F
    try: main()
    except Exception: F.void.append("crash"); F.log(traceback.format_exc()[-1800:])  # noqa: BLE001
    open(F.O + "/SUMMARY.md", "w").write("void: %s\n" % F.void)
