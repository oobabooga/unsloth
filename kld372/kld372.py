#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""kld372.py WORK TAG: accuracy of GGML_HIP_MMQ_F16_WMMA for Gemma-4-26B UD-Q4_K_XL on gfx1151 Linux, published ROCm package. KLD of every arm against the same file on the CPU, chat text, 8 pieces of 8,192 tokens, 32,768 scored tokens.
Limits, written before the run: mean KLD and 99% value with the switch at most those without it, or above them by no more than a smaller micro-batch (384, 256) moves them; the two runs without the switch are the same; the log line of both kernels with the switch and none without."""
import json, os, re, subprocess, sys
import on372 as A
W = A.W; O = A.O; M = A.M; void = []; R = {}; SW = A.SW


def run(name, tool, args, sw):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update({SW: sw, "LD_LIBRARY_PATH": os.path.dirname(tool), "ROCR_VISIBLE_DEVICES": "0"}); lf = os.path.join(O, "kld_%s.log" % name.replace(" ", "_"))
    rc = subprocess.run([tool] + args, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e, cwd=os.path.dirname(tool), timeout=5400).returncode; t = open(lf, errors="replace").read(); g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
    R[name] = {"rc": rc, "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+)"), "pm": g(r"Mean\s+KLD:\s*-?[\d.]+ ±\s+([\d.]+)"), "median": g(r"Median\s+KLD:\s*(-?[\d.]+)"), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"), "max": g(r"Maximum KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "kernels": sorted(set(A.LINE.findall(t)))}
    A.log(name, json.dumps(R[name]), "" if not rc else t[-1500:]); return R[name]


def main():
    [os.makedirs(x, exist_ok=True) for x in (O, M)]; n, s = A.GG[0]; m = os.path.join(M, n.split("/")[-1]); A.fetch(A.HF + n, m, s); d = os.path.dirname(A.pkg(sys.argv[2], os.path.join(W, "new"))); t = os.path.join(d, "llama-perplexity"); A.log("files ready"); f = os.path.join(A.HERE, "chat.txt"); bf = os.path.join(W, "ref.bin")
    base = lambda ub: ["-m", m, "-fa", "on", "-f", f, "-c", "8192", "-b", "2048", "-ub", str(ub), "--chunks", "8", "--kl-divergence-base", bf, "-lv", "4"]  # noqa: E731
    r = run("cpu reference", t, base(512) + ["-dev", "none", "-ngl", "0", "--no-op-offload", "-t", "16"], "0")
    if r["rc"] or not os.path.exists(bf):
        void.append("no reference"); return
    for name, ub, sw in (("off", 512, "0"), ("on", 512, "1"), ("off again", 512, "0"), ("off ub384", 384, "0"), ("off ub256", 256, "0"), ("on ub384", 384, "1"), ("off ub1120", 1120, "0"), ("on ub1120", 1120, "1")):
        r = run(name, t, base(ub) + ["-ngl", "99", "--kl-divergence"], sw)
        if r["rc"] or r["mean"] is None: void.append(name + " has no KLD")
        if (sw == "1") != (len(r["kernels"]) == 2): void.append("%s: kernels in the log %s" % (name, r["kernels"]))


def report():
    L = ["# KLD of %s for Gemma-4-26B UD-Q4_K_XL against the CPU, %s, gfx1151 ROCm Linux" % (SW, sys.argv[2]), "void: %s" % void, "", "| arm | mean KLD | +- | median | 99% | worst | same top token | PPL | kernels |", "|---|" + "---|" * 8]
    L += ["| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (k, *(r[x] for x in ("mean", "pm", "median", "p99", "max", "top1", "ppl")), " + ".join(r["kernels"]) or "none") for k, r in R.items()]
    try:
        v = lambda n, k: float(R[n][k]); bad = []  # noqa: E731
        for k in ("mean", "p99"):
            slack = max(abs(v(x, k) - v("off", k)) for x in ("off again", "off ub384", "off ub256"))
            for on, off in (("on", "off"), ("on ub384", "off ub384"), ("on ub1120", "off ub1120")):
                L.append("%s %s against %s: %+.6f, allowed +%.6f" % (k, on, off, v(on, k) - v(off, k), slack)); v(on, k) - v(off, k) > slack and bad.append(on + " " + k)
        L.append("VERDICT " + ("FAIL " + ", ".join(bad) if bad else "PASS"))
    except Exception as x:  # noqa: BLE001
        void.append(repr(x)); L[1] = "void: %s" % void
    json.dump(R, open(O + "/kld.json", "w"), indent=1); open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as x:  # noqa: BLE001
        void.append(repr(x)[:600]); raise
    finally:
        report()
