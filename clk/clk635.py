#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""clk635.py WORK clk: why do the expert and dense products of Inkling 2 take 6 to 10% longer on gfx1151 with the new attention kernel (row 635), at equal launches?
Traced 32K prompts in the order off, c, c, off, c, off, 45 s idle before each. For every start: time of four kernels per micro-batch (two limited by computing, two by memory), and beside them every 0.1 s the
clocks, power and temperature that the driver reports (hwmon, pp_dpm_*, gpu_metrics as raw bytes).
Reading, fixed before the run. CLOCK: products per micro-batch start equal in off and c and drift apart during the prompt, the reported graphics clock during the products is lower in c by about the same factor, and the
memory-limited kernels stay within 2%. NOT CLOCK: the products are slower from the first micro-batch on, or the clock is equal.
Public files only, sha256 checked, no token. Result: out/SUMMARY.md, clk.json, sens_*.json."""
import concurrent.futures as cf, glob, json, os, re, statistics as st, struct, tarfile, threading, time, traceback
import steps635 as R
O = R.O; void = R.void
KS = {"experts 64 rows (computing)": "mul_mat_q<T40, 64", "dense 8 bit (computing)": "mul_mat_q<T8, 128", "depth mixing (memory)": "depth_mix_f32<192", "expert sum (memory)": "moe_weighted_reduction"}
ATT = ("flash_attn_ext_f16<128, 128, 64", "fa128_kernel")


class Sensors:
    def __init__(s):
        s.f = {}; s.rows = []; s.on = False
        for d in glob.glob("/sys/class/drm/card*/device"):
            if not os.path.exists(d + "/gpu_busy_percent"): continue
            for n in ("gpu_busy_percent", "pp_dpm_sclk", "pp_dpm_mclk", "pp_dpm_fclk", "gpu_metrics"): s.f[n] = d + "/" + n
            for h in glob.glob(d + "/hwmon/hwmon*"):
                for n in ("freq1_input", "freq2_input", "power1_average", "power1_input", "temp1_input", "in0_input"): s.f[n] = h + "/" + n
        s.f = {n: p for n, p in s.f.items() if os.access(p, os.R_OK)}

    def read(s):
        r = {"t": time.monotonic()}
        for n, p in s.f.items():
            try: b = open(p, "rb").read()
            except OSError: continue
            if n == "gpu_metrics": r[n] = b.hex()
            elif n.startswith("pp_dpm"): m = re.search(rb"(\d+)Mhz \*", b); r[n] = int(m[1]) if m else None
            else: r[n] = int(b or 0)
        return r

    def start(s):
        s.rows = []; s.on = True; s.th = threading.Thread(target=s.loop, daemon=True); s.th.start()

    def loop(s):
        while s.on: s.rows.append(s.read()); time.sleep(0.1)

    def stop(s): s.on = False; s.th.join(5); return s.rows


def events(tr):
    EV = re.compile(r'^\{"name":"(.*?)","ph":"X","pid":\d+,"tid":\d+,"ts":([\d.]+),"dur":([\d.]+),"args":\{"queue_id"'); fs = glob.glob(tr[:-5] + "*"); E = []
    for l in open(max(fs, key=os.path.getsize), errors="replace") if fs else []:
        q = EV.match(l)
        if q: E.append((float(q[2]) / 1e6, float(q[3]) / 1e6, re.sub(r"^\w+ (?=\w)", "", q[1].replace("(anonymous namespace)::", "").replace("(ggml_type)", "T").replace("static ", ""))))
    [os.remove(x) for x in fs]; E.sort(); return E


def per_batch(E):
    """seconds of each kernel in each micro-batch of the long prompt: 48 attention launches of the prompt kernel are one micro-batch"""
    at = [i for i, e in enumerate(E) if any(a in e[2] for a in ATT)]; n = len(at) // 48; out = []
    for b in range(n):
        lo = at[48 * b]; hi = at[48 * (b + 1)] if b + 1 < n else len(E); w = E[lo:hi]
        out.append(dict({k: sum(e[1] for e in w if p in e[2]) for k, p in KS.items()}, attention=sum(e[1] for e in w if any(a in e[2] for a in ATT)), t0=w[0][0], t1=E[hi - 1][0] + E[hi - 1][1], n=sum(KS["experts 64 rows (computing)"] in e[2] for e in w)))
    return out


def main():
    [os.makedirs(os.path.join(R.W, x), exist_ok=True) for x in ("out", "m", "bins")]
    with cf.ThreadPoolExecutor(4) as e: G = list(e.map(lambda f: R.V.fetch(f[0], R.P(f[1]), f[2]), R.F + [(u + n, n, s) for u, n, s in json.load(open(R.HERE + "/files.json")) if "nkling" in n]))
    if not all(x[0] for x in G): void.append("download"); return None
    d = os.path.join(R.W, "bins", "rel"); tarfile.open(R.P("b.tgz")).extractall(d); bins = {"rel": d}; R.build(bins)
    if "pin" not in bins: return None
    S = Sensors(); R.log("sensors", {k: v for k, v in S.f.items()}); R.log("first reading", {k: v for k, v in S.read().items() if k != "gpu_metrics"}); D = []
    for i, a in enumerate(("off", "c", "c", "off", "c", "off")):
        time.sleep(0 if R.DRY else 45); tr = "%s/trace_%d.json" % (R.W, i); S.start(); m0 = time.monotonic(); R.start(bins, "ink", a, 0, ["pp32k"], tr); m1 = time.monotonic(); s = S.stop(); json.dump(s, open(O + "/sens_%d_%s.json" % (i, a), "w"))
        try: b = per_batch(events(tr))
        except Exception: void.append("trace %d" % i); R.log(traceback.format_exc()[-600:]); continue  # noqa: BLE001
        D.append({"i": i, "arm": a, "m0": m0, "m1": m1, "batches": b}); json.dump(D, open(O + "/clk.json", "w")); R.log(i, a, len(b), "micro-batches,", "experts per micro-batch, first and last five, ms", [round(1e3 * x["experts 64 rows (computing)"]) for x in b[:5] + b[-5:]])
    return D


def table(D):
    A = {a: [x["batches"] for x in D if x["arm"] == a] for a in ("off", "c")}; n = min(len(b) for v in A.values() for b in v); L = ["| micro-batches | " + " | ".join("%s, c / off" % k for k in KS) + " |", "|---|" + "---|" * len(KS)]
    # the first group skips the short chat before the prompt; whole batches only
    for lo, hi in ((1, 4), (4, 9), (9, 17), (17, 25), (25, n - 1)):
        r = {a: {k: st.mean(sum(x[k] for x in b[lo:hi]) for b in v) for k in KS} for a, v in A.items()}; L.append("| %d to %d | " % (lo, hi - 1) + " | ".join("%.3f" % (r["c"][k] / r["off"][k]) if r["off"][k] else "-" for k in KS) + " |")
    return L


def clocks(D):
    """median of every sensor over the last 60% of the busy time of a start"""
    L = ["| start | " + " | ".join(("freq1_input, MHz", "pp_dpm_sclk", "pp_dpm_mclk", "pp_dpm_fclk", "power, W", "temperature, C")) + " |", "|---|---|---|---|---|---|---|"]
    for x in D:
        s = [q for q in json.load(open(O + "/sens_%d_%s.json" % (x["i"], x["arm"]))) if (q.get("gpu_busy_percent") or 0) > 80]; s = s[int(0.4 * len(s)):]; m = lambda k, f=1: "%.0f" % (st.median([q[k] for q in s if q.get(k) is not None]) / f) if any(q.get(k) is not None for q in s) else "-"
        L.append("| %d %s | %s | %s | %s | %s | %s | %s |" % (x["i"], x["arm"], m("freq1_input", 1e6), m("pp_dpm_sclk"), m("pp_dpm_mclk"), m("pp_dpm_fclk"), m("power1_average", 1e6) if m("power1_average", 1e6) != "-" else m("power1_input", 1e6), m("temp1_input", 1e3)))
    return L


if __name__ == "__main__":
    D = None; L = []
    try:
        D = main()
        if D: L = ["## products per micro-batch, new kernel against today", ""] + table(D) + ["", "## what the driver reports, median over the last 60% of the busy time", ""] + clocks(D)
    except Exception: void.append("exception"); print(traceback.format_exc(), flush=True)  # noqa: BLE001
    finally:
        t = "\n".join(["# Row 635: why the other kernels get slower with the new attention kernel, gfx1151", "void: %s" % void, ""] + (L or ["no table"])); open(O + "/SUMMARY.md", "w").write(t + "\n"); print(t, flush=True)
