#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ259.py: row 259 (GGML_CPU_REPACK_MMID_GEMM) verdict from run259.sh output.
usage: summ259.py OUT_DIR | summ259.py --selftest
Per model x threads: medians over rounds of R / G / N / R_aa / G_aa; band = max A/A deviation (R_aa vs R, G_aa vs G) per metric.
Gates
  VOID     any arm/metric missing; engagement probe G has no 'engaged' line or R has one; KLD G log not engaged or R base log engaged;
           prefill A/A band > 3%.
  NUMERICS level read from the G KLD log's engagement line. The route reuses the stock row-quantized activations bit-for-bit.
           level 1 (q8_0-activation layouts): exact, KLD(G) <= 1e-9, same-top 100%, greedy G == R on every prompt.
           level 2 (adds q8_K layouts, e.g. q4_K): gemm folds sub-block sums into float per sub-block where gemv folds per
           super-block, so KLD > 0 is expected: KLD(G) <= 5e-4, same-top >= 99.0%, KLD(G) <= 0.1 x KLD(N). R_ub256 and R_aa
           are reported as stock context only (stock MoE is gemv at every ubatch, so ub jitter does not exercise this order).
  DECODE   tg64, pp4, pp8: |G/R - 1| <= max(1.5%, 2 x band)  (the route cannot engage below 9 rows per expert)
  SPEED    prefill cells (pp512, pp2048, pp4096, pp4096@ub2048): gain = G/R - 1; GO if min gain >= +8% and > 2 x band,
           WEAK if min gain > 2 x band, else FLAT; capture = (G - R) / (N - R) reported.
  ROW      PASS = numerics PASS on every KLD model + no decode regression + GO on gemma (or on every model when gemma is absent);
           PASS_WEAK = numerics + decode OK but only WEAK; FAIL otherwise; VOID wins over everything.
exit 0 PASS / PASS_WEAK, 1 FAIL, 2 VOID."""
import glob, json, os, re, statistics, sys

ARMS = ("R", "G", "N", "R_aa", "G_aa")
PREFILL = ("pp512", "pp2048", "pp4096", "pp4096ub2048")
DECODE = ("pp4", "pp8", "tg64")


def bench_rows(path, kind):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        line = line.strip()
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        npr, ng = d.get("n_prompt", 0), d.get("n_gen", 0)
        if kind == "ub":
            key = f"pp{npr}ub{d.get('n_ubatch')}"
        elif ng > 0:
            key = f"tg{ng}"
        else:
            key = f"pp{npr}"
        out[key] = float(d["avg_ts"])
    return out


def kld(path):
    if not os.path.exists(path):
        return None
    s = open(path, errors="replace").read()
    m = re.findall(r"Mean\s+KLD:\s+(-?[0-9.]+)", s)
    t = re.findall(r"Same top p:\s+([0-9.]+)", s)
    if not m or not t:
        return None
    return {"kld": max(0.0, float(m[-1])), "same_top": float(t[-1]), "engaged": s.count("GGML_CPU_REPACK_MMID_GEMM engaged")}


def summarize(out):
    files = glob.glob(os.path.join(out, "b_*_t*_*_r*.pp.jsonl"))
    rx = re.compile(r"b_(.+)_t(\d+)_(R|G|N|R_aa|G_aa)_r(\d+)\.pp\.jsonl$")
    data = {}
    for f in files:
        m = rx.search(os.path.basename(f))
        if not m:
            continue
        name, t, a, r = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
        base = f[: -len(".pp.jsonl")]
        vals = {}
        vals.update(bench_rows(base + ".pp.jsonl", "pp"))
        vals.update(bench_rows(base + ".ub.jsonl", "ub"))
        vals.update(bench_rows(base + ".tg.jsonl", "tg"))
        data.setdefault((name, t), {}).setdefault(a, []).append(vals)
    res = {"cells": [], "kld": {}, "void": [], "verdict": None}
    if not data:
        res["void"].append("no llama-bench output")
    models = sorted({k[0] for k in data})
    for name in models:
        for a in ("R", "G"):
            p = os.path.join(out, f"eng_{name}_{a}.log")
            n = open(p, errors="replace").read().count("GGML_CPU_REPACK_MMID_GEMM engaged") if os.path.exists(p) else None
            if n is None or (a == "G" and n == 0) or (a == "R" and n > 0):
                res["void"].append(f"{name}: engagement probe {a} = {n}")
    decode_bad, gains_ok, numerics_bad = [], {}, []
    for (name, t), arms in sorted(data.items()):
        cell = {"model": name, "threads": t, "metrics": {}}
        for a in ARMS:
            if a not in arms:
                res["void"].append(f"{name} t{t}: arm {a} missing")
        if any(a not in arms for a in ARMS):
            continue
        nr = {a: len(arms[a]) for a in ARMS}
        if len(set(nr.values())) != 1:
            res["void"].append(f"{name} t{t}: unequal rounds per arm {nr}")
        med = {}
        for a in ARMS:
            med[a] = {}
            for k in PREFILL + DECODE:
                xs = [v[k] for v in arms[a] if k in v]
                if len(xs) != len(arms[a]) or not xs:
                    res["void"].append(f"{name} t{t} {a}: {k} missing")
                    continue
                med[a][k] = statistics.median(xs)
        ok_cell = True
        min_gain, all_beyond = None, True
        for k in PREFILL + DECODE:
            if not all(k in med[a] for a in ARMS):
                ok_cell = False
                continue
            R, G, N = med["R"][k], med["G"][k], med["N"][k]
            band = max(abs(med["R_aa"][k] / R - 1), abs(med["G_aa"][k] / G - 1))
            gain = G / R - 1
            capture = (G - R) / (N - R) if abs(N - R) > 1e-9 else None
            cell["metrics"][k] = {"R": round(R, 2), "G": round(G, 2), "N": round(N, 2), "gain_pct": round(100 * gain, 2),
                                  "band_pct": round(100 * band, 2), "N_gain_pct": round(100 * (N / R - 1), 2),
                                  "capture": None if capture is None else round(capture, 2)}
            if k in PREFILL:
                if band > 0.03:
                    res["void"].append(f"{name} t{t} {k}: A/A band {100 * band:.1f}% > 3%")
                min_gain = gain if min_gain is None else min(min_gain, gain)
                if not gain > 2 * band:
                    all_beyond = False
            else:
                if abs(gain) > max(0.015, 2 * band):
                    decode_bad.append(f"{name} t{t} {k} {100 * gain:+.2f}% (band {100 * band:.2f}%)")
        if ok_cell and min_gain is not None:
            cls = "GO" if (min_gain >= 0.08 and all_beyond) else ("WEAK" if all_beyond and min_gain > 0 else "FLAT")
            cell["speed"] = cls
            cell["min_prefill_gain_pct"] = round(100 * min_gain, 2)
            gains_ok.setdefault(name, []).append(cls)
        res["cells"].append(cell)
    # KLD
    for name in models:
        k = {a: kld(os.path.join(out, f"kld_{name}_{a}.log")) for a in ("G", "R_aa", "N", "R_ub256")}
        base = os.path.join(out, f"kld_{name}_R.log")
        base_eng = open(base, errors="replace").read().count("GGML_CPU_REPACK_MMID_GEMM engaged") if os.path.exists(base) else None
        if all(v is None for v in k.values()):
            res["kld"][name] = "not run"
            continue
        if any(v is None for v in k.values()) or base_eng is None:
            res["void"].append(f"{name}: KLD log missing / unparsable")
            continue
        if k["G"]["engaged"] == 0 or base_eng > 0:
            res["void"].append(f"{name}: KLD engagement G={k['G']['engaged']} R_base={base_eng}")
            continue
        txt = open(os.path.join(out, f"kld_{name}_G.log"), errors="replace").read()
        lv = sorted({int(x) for x in re.findall(r"engaged: level (\d)", txt)})
        level = lv[-1] if lv else None
        greedy = []
        for pr in sorted(glob.glob(os.path.join(out, f"gen_{name}_p*_R.txt"))):
            pg = pr[:-len("_R.txt")] + "_G.txt"
            greedy.append(os.path.exists(pg) and open(pr, "rb").read() == open(pg, "rb").read())
        if level == 1:
            ok = k["G"]["kld"] <= 1e-9 and k["G"]["same_top"] >= 100.0 and bool(greedy) and all(greedy)
        else:
            ok = k["G"]["kld"] <= 5e-4 and k["G"]["same_top"] >= 99.0 and k["G"]["kld"] <= 0.1 * max(k["N"]["kld"], 1e-12)
        res["kld"][name] = {a: k[a] for a in k}
        res["kld"][name]["level"] = level
        res["kld"][name]["greedy_G_eq_R"] = greedy
        res["kld"][name]["numerics"] = "PASS" if ok else "FAIL"
        if not ok:
            numerics_bad.append(name)
    gate_models = [m for m in gains_ok if "gemma" in m.lower()] or list(gains_ok)
    go = bool(gate_models) and all(all(c == "GO" for c in gains_ok[m]) for m in gate_models)
    weak = bool(gate_models) and all(all(c in ("GO", "WEAK") for c in gains_ok[m]) for m in gate_models)
    res["decode_regressions"] = decode_bad
    res["numerics_fail"] = numerics_bad
    if res["void"]:
        res["verdict"] = "VOID"
    elif numerics_bad or decode_bad:
        res["verdict"] = "FAIL"
    elif go:
        res["verdict"] = "PASS"
    elif weak:
        res["verdict"] = "PASS_WEAK"
    else:
        res["verdict"] = "FAIL"
    return res


def selftest():
    import tempfile
    # r183 Zen 5 medians (R, N) for gemma t16 / qwen4 t16; G planted at R x 1.15 (gemma) / x 1.05 (qwen4)
    r183 = {"gemma-4-26B-A4B-it-UD-Q4_K_XL": {"pp512": (237.6, 275.5), "pp2048": (201.4, 233.5), "pp4096": (195.6, 227.6),
                                               "pp4096ub2048": (190.0, 225.0), "pp4": (69.2, 68.3), "pp8": (60.0, 60.0), "tg64": (28.08, 28.08)},
            "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002": {"pp512": (250.5, 261.7), "pp2048": (227.1, 237.0), "pp4096": (201.1, 207.5),
                                                         "pp4096ub2048": (200.0, 207.0), "pp4": (58.1, 58.4), "pp8": (50.0, 50.0), "tg64": (28.02, 28.03)}}
    gainmap = {"gemma-4-26B-A4B-it-UD-Q4_K_XL": 1.15, "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002": 1.05}

    def build(td, plant=None):
        for name, cells in r183.items():
            for a in ("R", "G"):
                with open(os.path.join(td, f"eng_{name}_{a}.log"), "w") as f:
                    f.write("x\n" + ("forward_mul_mat_id: GGML_CPU_REPACK_MMID_GEMM engaged: q4_K\n" if a == "G" and plant != "noeng" else ""))
            for r in (1, 2, 3):
                for a in ARMS:
                    def v(k):
                        R, N = cells[k]
                        if a.startswith("R"):
                            x = R
                        elif a == "N":
                            x = N
                        else:
                            x = R * (gainmap[name] if k in PREFILL else 1.0)
                            if plant == "decode" and k == "tg64":
                                x = R * 0.95
                        jitter = 1 + 0.002 * ((r + len(a)) % 3 - 1)
                        return x * jitter
                    base = os.path.join(td, f"b_{name}_t16_{a}_r{r}")
                    if plant == "missing" and a == "G_aa" and r == 2:
                        continue
                    with open(base + ".pp.jsonl", "w") as f:
                        for p in (512, 2048, 4096):
                            f.write(json.dumps({"n_prompt": p, "n_gen": 0, "n_ubatch": 512, "avg_ts": v(f"pp{p}")}) + "\n")
                    with open(base + ".ub.jsonl", "w") as f:
                        f.write(json.dumps({"n_prompt": 4096, "n_gen": 0, "n_ubatch": 2048, "avg_ts": v("pp4096ub2048")}) + "\n")
                    with open(base + ".tg.jsonl", "w") as f:
                        for p in (4, 8):
                            f.write(json.dumps({"n_prompt": p, "n_gen": 0, "n_ubatch": 512, "avg_ts": v(f"pp{p}")}) + "\n")
                        f.write(json.dumps({"n_prompt": 0, "n_gen": 64, "n_ubatch": 512, "avg_ts": v("tg64")}) + "\n")
            if "Qwen4" in name:
                vals = {"G": (2e-6, 99.9, 1), "R_aa": (0.0, 100.0, 0), "N": (0.021756, 94.23, 0), "R_ub256": (3e-6, 99.8, 0)}
                lvl = 2
                if plant == "kld":
                    vals["G"] = (0.0105, 96.0, 1)
                if plant == "lvl1":   # level 1 must be exact: a tiny KLD fails it
                    lvl = 1
                if plant == "lvl1ok":
                    lvl = 1; vals["G"] = (0.0, 100.0, 1)
                for a, (kv, st, eng) in vals.items():
                    with open(os.path.join(td, f"kld_{name}_{a}.log"), "w") as f:
                        f.write((f"x: GGML_CPU_REPACK_MMID_GEMM engaged: level {lvl}, q4_K 8x8 via q8_K\n" * eng) + f"Mean    KLD:   {kv:.6f} ±   0.000001\nSame top p:  {st:.3f} ±  0.1 %\n")
                for pi in (1, 2):
                    for a in ("R", "G"):
                        with open(os.path.join(td, f"gen_{name}_p{pi}_{a}.txt"), "w") as f:
                            f.write("same text" if not (plant == "lvl1ok" and pi == 2 and a == "G" and False) else "other")
                with open(os.path.join(td, f"kld_{name}_R.log"), "w") as f:
                    f.write("base\n")
        return td

    ok = True
    for plant, want in ((None, "PASS"), ("decode", "FAIL"), ("kld", "FAIL"), ("noeng", "VOID"), ("missing", "VOID"), ("lvl1", "FAIL"), ("lvl1ok", "PASS")):
        with tempfile.TemporaryDirectory() as td:
            r = summarize(build(td, plant))
            good = r["verdict"] == want
            ok &= good
            print(f"selftest plant={plant}: verdict {r['verdict']} want {want} {'ok' if good else 'BAD'}")
            if plant is None:
                for c in r["cells"]:
                    print("   ", c["model"][:24], "t", c["threads"], c.get("speed"), "min gain", c.get("min_prefill_gain_pct"),
                          "capture pp512", c["metrics"]["pp512"]["capture"])
    with tempfile.TemporaryDirectory() as td:
        r = summarize(td)
        good = r["verdict"] == "VOID"
        ok &= good
        print(f"selftest empty: verdict {r['verdict']} want VOID {'ok' if good else 'BAD'}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--selftest"]:
        sys.exit(selftest())
    r = summarize(sys.argv[1])
    print(json.dumps(r, indent=1))
    print("VERDICT", r["verdict"])
    sys.exit({"PASS": 0, "PASS_WEAK": 0, "FAIL": 1, "VOID": 2}[r["verdict"]])
