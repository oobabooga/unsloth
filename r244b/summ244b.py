#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ244b.py OUT | --self-test : row 244(b) step-0 verdict per model x thread count.
Medians over rounds per arm; g(x) = N/R - 1 per metric; band = max(|R_aa/R - 1|, |N_aa/N - 1|) over the four metrics (>= 1%).
Per cell:
  ROUTE_GO    best prefill gain (pp512 / pp4096) >= +10% and > 2 x band: a width-routed MUL_MAT_ID (repack gemv for n_tok <= 8,
              raw tiled / gemm for prompt widths) is worth writing; its ceiling is that prefill gain with no decode loss.
  ROUTE_WEAK  +3..10% beyond 2 x band.      CLOSE   below that.
  'decode cost' = g(tg64) and g(pp4): what a plain --no-repack trade (zero code) would lose.
Exactness: KLD(R_aa) must be 0 (CPU is deterministic at fixed threads) else VOID; KLD(N) is reported (different kernels);
KLD(N) > 0.002 flags that a routed patch must carry its own KLD gate. A cell whose band is > 5% is NOISY (host too loud);
all cells NOISY = VOID. Exit 0 if any cell is ROUTE_GO, 1 ROUTE_WEAK, 2 CLOSE, 4 VOID.
"""
import glob, json, os, re, statistics, sys, tempfile

METRICS = ("pp512", "pp2048", "pp4096", "pp4", "tg64")
PREFILL = ("pp512", "pp2048", "pp4096")


def rows(path):
    out = {}
    try:
        for l in open(path):
            l = l.strip()
            if not l.startswith("{"):
                continue
            j = json.loads(l)
            np_, ng = int(j.get("n_prompt", 0)), int(j.get("n_gen", 0))
            key = ("pp%d" % np_) if ng == 0 else ("tg%d" % ng)
            out[key] = float(j["avg_ts"])
    except OSError:
        pass
    return out


def kld(path):
    try:
        t = open(path, errors="replace").read()
    except OSError:
        return None, None
    k = re.findall(r"Mean\s+KLD:\s+([-\d.]+)", t)
    s = re.findall(r"Same top p:\s+([\d.]+)", t)
    return (float(k[-1]) if k else None), (float(s[-1]) if s else None)


def summarize(out):
    cells = {}
    for f in glob.glob(os.path.join(out, "b_*_t*_*_r*.pp.jsonl")):
        m = re.match(r"b_(.+)_t(\d+)_(R|N|R_aa|N_aa)_r(\d+)\.pp\.jsonl$", os.path.basename(f))
        if not m:
            continue
        name, t, arm, r = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
        v = rows(f)
        v.update(rows(f.replace(".pp.jsonl", ".tg.jsonl")))
        cells.setdefault((name, t), {}).setdefault(arm, []).append(v)
    res = {"cells": {}, "kld": {}}
    codes = []
    for (name, t), arms in sorted(cells.items()):
        med = {a: {k: statistics.median([x[k] for x in vs if k in x]) for k in METRICS if any(k in x for x in vs)}
               for a, vs in arms.items()}
        if not all(a in med for a in ("R", "N", "R_aa", "N_aa")):
            continue
        g = {k: med["N"][k] / med["R"][k] - 1 for k in METRICS if k in med["N"] and k in med["R"]}
        band = max([abs(med["R_aa"][k] / med["R"][k] - 1) for k in g] + [abs(med["N_aa"][k] / med["N"][k] - 1) for k in g] + [0.01])
        best = max([g[k] for k in PREFILL if k in g] or [-1])
        if band > 0.05:
            v = "NOISY"
        elif best >= 0.10 and best > 2 * band:
            v = "ROUTE_GO"
        elif best >= 0.03 and best > 2 * band:
            v = "ROUTE_WEAK"
        else:
            v = "CLOSE"
        codes.append(v)
        res["cells"]["%s/t%d" % (name, t)] = {"verdict": v, "gain": {k: round(x, 4) for k, x in g.items()}, "band": round(band, 4),
                                             "median": med, "n_rounds": {a: len(x) for a, x in arms.items()}}
    void = False
    for f in glob.glob(os.path.join(out, "kld_*_N.log")):
        name = os.path.basename(f)[4:-6]
        kn, tn = kld(f)
        ka, ta = kld(f.replace("_N.log", "_R_aa.log"))
        res["kld"][name] = {"N": kn, "N_top1": tn, "R_aa": ka, "R_aa_top1": ta, "N_flag": kn is not None and kn > 0.002}
        if ka is None or ka != 0.0:
            void = True
    if codes and all(c == "NOISY" for c in codes):
        void = True
    if void or not codes:
        res["verdict"] = "VOID" if void else "INCOMPLETE"
    else:
        res["verdict"] = "ROUTE_GO" if "ROUTE_GO" in codes else ("ROUTE_WEAK" if "ROUTE_WEAK" in codes else "CLOSE")
    return res


def report(res):
    print("VERDICT", res["verdict"])
    for c, x in res["cells"].items():
        g = x["gain"]
        pre = " ".join("%s %+.1f%%" % (k, 100 * g[k]) for k in PREFILL if k in g)
        print("%-40s %-10s band %.1f%% | N/R-1: %s | decode cost pp4 %+.1f%% tg64 %+.1f%% | R pp512 %.1f tg64 %.2f%s" % (
            c, x["verdict"], 100 * x["band"], pre, 100 * g.get("pp4", 0), 100 * g.get("tg64", 0),
            x["median"]["R"].get("pp512", 0), x["median"]["R"].get("tg64", 0), "  NOISY (band > 5%: rerun on a quiet host)" if x["band"] > 0.05 else ""))
    for n, k in res["kld"].items():
        print("KLD %s: N %s (top1 %s) R_aa %s%s" % (n, k["N"], k["N_top1"], k["R_aa"], "  FLAG N > 0.002" if k["N_flag"] else ""))


def _mk(out, pp_gain=0.4, aa_kld="0.000000"):
    os.makedirs(out, exist_ok=True)
    base = {"pp512": 100.0, "pp4096": 90.0, "pp4": 30.0, "tg64": 12.0}
    for r in (1, 2, 3):
        for a in ("R", "N", "R_aa", "N_aa"):
            f = os.path.join(out, "b_toy_t8_%s_r%d" % (a, r))
            j = 1 + 0.002 * ((r + len(a)) % 3)
            with open(f + ".pp.jsonl", "w") as fp, open(f + ".tg.jsonl", "w") as ft:
                for k, v in base.items():
                    if a.startswith("N"):
                        v *= (1 + pp_gain) if k.startswith("pp") and k != "pp4" else 0.8
                    n_p, n_g = (int(k[2:]), 0) if k.startswith("pp") else (0, int(k[2:]))
                    (fp if k in ("pp512", "pp4096") else ft).write(json.dumps({"n_prompt": n_p, "n_gen": n_g, "avg_ts": v * j}) + "\n")
    open(os.path.join(out, "kld_toy_N.log"), "w").write("Mean    KLD:   0.000800 ±   0.0001\nSame top p:  99.100 ± 0.1 %\n")
    open(os.path.join(out, "kld_toy_R_aa.log"), "w").write("Mean    KLD:   %s ±   0.0\nSame top p: 100.000 ± 0.0 %%\n" % aa_kld)


def self_test():
    ok = True
    for nm, kw, want in (("go", {}, "ROUTE_GO"), ("weak", {"pp_gain": 0.05}, "ROUTE_WEAK"), ("close", {"pp_gain": 0.01}, "CLOSE"),
                         ("void", {"aa_kld": "0.000300"}, "VOID")):
        with tempfile.TemporaryDirectory() as d:
            _mk(d, **kw)
            v = summarize(d)["verdict"]
        print("self-test %-6s %-10s want %s" % (nm, v, want))
        ok &= v == want
    print("SELF-TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1] == "--self-test":
        sys.exit(self_test())
    r = summarize(sys.argv[1])
    report(r)
    json.dump(r, open(os.path.join(sys.argv[1], "summary.json"), "w"), indent=1)
    sys.exit({"ROUTE_GO": 0, "ROUTE_WEAK": 1, "CLOSE": 2, "VOID": 4, "INCOMPLETE": 5}[r["verdict"]])
