#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""acc915.py WORK CTX CHUNKS : is Gemma-4-26B on gfx1151 as accurate with the kernel change of the public llama.cpp pull request 915? Reference: the same GGUF on the CPU (no GPU device), the same public text (WikiText-2, test part), context CTX, second half of each chunk scored.
x = published b13656-mix-852f67f source, rebuilt; pin = the same with the pull request; ctl = x at another micro-batch (512 instead of 1120), which shows how much rounding alone moves the numbers.
LIMIT, written down before the run, per context size, paired over the chunks against x: mean KL of pin at most 0.001 larger and the upper end of its 95 percent range at most 0.003; the same two limits for the mean NLL. Mean above 0.001 = FAIL, only the upper end above 0.003 = NOT PROVEN. If pin and x give the same numbers in every chunk, the changed kernel did not run: VOID."""
import concurrent.futures as cf, json, math, os, re, statistics as st, subprocess, sys, tarfile, time, traceback
import fix6 as F
O, W, V, void, log = F.O, F.W, F.V, F.void, F.log; C, N = int(sys.argv[2]), int(sys.argv[3]); H = os.path.dirname(os.path.abspath(__file__)); T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 7: 2.36, 15: 2.13}
ROW = re.compile(r"^\s*(\d+)\s+([\d.]+) ±\s+[\d.]+\s+(-?[\d.]+) ±\s+[\d.]+\s+(-?[\d.]+) ±\s+[\d.]+\s+[\d.]+ ±\s+[\d.]+ %\s+([\d.]+) ±", re.M)


def run(tag, d, args, lim):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(F.PL["g26"]["env"], LD_LIBRARY_PATH=d); lf = "%s/acc_%s.log" % (O, tag); t = time.time()
    r = subprocess.run([d + "/llama-perplexity", "-m", F.P("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"), "-f", H + "/wiki.txt", "-c", str(C), "-b", "2048", "--chunks", str(N), "-fa", "on", "--fit", "off", "-np", "1", "--kl-divergence-base", W + "/ref.bin"] + args, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e, timeout=lim); x = open(lf, errors="replace").read(); log(tag, "rc", r.returncode, "%.0f s" % (time.time() - t)); assert r.returncode == 0, x[-600:]
    return x


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]; L = [f for f in F.F if f[1] != "a.tgz"] + [(F.HF + u + n, n, s) for u, n, s in F.M["g26"][:1]]
    with cf.ThreadPoolExecutor(5) as e: R = list(e.map(lambda f: V.fetch(f[0], F.P(f[1]), f[2]), L))
    [log(*x) for x in R]; assert all(x[0] for x in R), "download"
    d = os.path.join(W, "bins", "r15"); tarfile.open(F.P("b.tgz")).extractall(d); bins = {"r15": d}; F.build(bins); assert not void, void
    x = run("ref_cpu", d, ["--device", "none", "-ngl", "0", "-ub", "512", "-t", "16"], 100 * 60); q = re.findall(r"\[(\d+)\]([\d.]+)", x); log("reference on the CPU: PPL", q[-1] if q else x[-200:]); A = {}
    for tag, b, ub in (("x", "x", 1120), ("pin", "pin", 1120), ("ctl", "x", 512)):
        r = [(int(a), float(p), float(l), float(k), float(t)) for a, p, l, k, t in ROW.findall(run(tag, bins[b], ["--kl-divergence", "-ngl", "99", "-ub", str(ub)], 40 * 60))]; assert len(r) == N, (tag, len(r))
        un = lambda i: [r[j][i] * (j + 1) - (r[j - 1][i] * j if j else 0) for j in range(N)]; A[tag] = {"kl": un(3), "nll": un(2), "all": r[-1]}; json.dump(A, open(O + "/acc.json", "w"))   # chunk by chunk from the running means  # noqa: E731
    S = ["context %d, %d chunks, %d scored tokens" % (C, N, N * (C // 2 - 1)), "", "| arm | mean KL to the CPU | NLL minus the CPU's | PPL | same top token |", "|---|---|---|---|---|"] + ["| %s | %.5f | %+.5f | %.4f | %.2f%% |" % (a, z["all"][3], z["all"][2], z["all"][1], z["all"][4]) for a, z in A.items()] + [""]; V2 = []
    for a in ("pin", "ctl"):
        for k, nm in (("kl", "mean KL"), ("nll", "mean NLL")):
            df = [u - v for u, v in zip(A[a][k], A["x"][k])]; m = st.mean(df); h = T95.get(N - 1, 2.2) * st.stdev(df) / math.sqrt(N); v = "FAIL" if m > .001 else "NOT PROVEN" if m + h > .003 else "PASS"; a == "pin" and V2.append(v)
            S.append("%s against x, %s: %+.5f (95 percent range %+.5f to %+.5f), larger in %d of %d chunks%s" % (a, nm, m, m - h, m + h, sum(q > 0 for q in df), N, ": " + v if a == "pin" else " (rounding alone)"))
    if A["pin"]["kl"] == A["x"]["kl"] and A["pin"]["nll"] == A["x"]["nll"]: void.append("pin and x are equal: the changed kernel did not run")
    S.append("ACC915 VERDICT context %d: %s" % (C, "VOID" if void else "FAIL" if "FAIL" in V2 else "NOT PROVEN" if "NOT PROVEN" in V2 else "PASS")); open(O + "/SUMMARY.md", "w").write("void: %s\n\n" % void + "\n".join(S) + "\n"); print("\n".join(S), flush=True)


if __name__ == "__main__":
    try: main()
    except Exception: log(traceback.format_exc()[-1800:]); open(O + "/SUMMARY.md", "a").write("void: ['crash']\n")  # noqa: BLE001
    try: os.remove(W + "/ref.bin")
    except OSError: pass
