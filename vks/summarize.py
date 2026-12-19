#!/usr/bin/env python3
"""summarize.py OUT_DIR: gates + verdict for vks.py (row 124 GGML_VK_SITU, Studio llama-server A/A on gfx1151). No GPU use.

Gates (correctness first; any VOID gate -> VOID, any FAIL gate -> FAIL, else PASS):
  VOID  build/device/model/capture-level void in vks_status.json; ops SITU 0/1 not 8/8 (vacuous = VOID); engagement:
        logger ON must show 48 SITU SCALE per full ub512 MoE graph and the nine-op deltas, OFF zero SITU; every ON launch prints
        "GGML_VK_SITU=1 -> fused SiTU enabled", no OFF launch prints a GGML_VK_SITU line, KILL0 prints "... off";
        OFF_aa text != OFF text (nondeterministic host); n_threads differs between arms; fewer than 2 complete rounds;
        A/A band > 2% on pp8k, d0 or d16k (BADHOST).
  FAIL  ON greedy md5 != OFF on any prompt / round; ON mean KLD > max(OFF_aa KLD, 0) + 1e-4; ON compute buffer > OFF + 1 MiB;
        pp8k median(ON/OFF) - 1 <= max(A/A_pp, 1.5%); d0 or d16k median(ON/OFF) < 1 - max(A/A_cell, 1%).
  PASS  otherwise. Tag ARGV=fallback when Studio's argv could not be captured (then the result is a llama-server A/A, not Studio's).
Writes OUT/SUMMARY.md, OUT/VERDICT.txt, OUT/gates.json; exit 0 PASS, 1 FAIL, 2 VOID.
"""
import glob, json, os, re, statistics as stt, sys
from collections import Counter

OUT = sys.argv[1]
st = json.load(open(os.path.join(OUT, "vks_status.json"), encoding="utf-8"))
G, VOID, FAIL, INFO = {}, [], [], []


def rd(p):
    try:
        return open(p, encoding="utf-8", errors="replace").read()
    except OSError:
        return ""


MM = re.compile(r"^MUL_MAT_ID (?:nvfp4|q8_0) m=2304 n=8 k=(2304|1152) n_expert=128 batch=512$")
OP = re.compile(r"^(.+?): (\d+) x [0-9.]+ us = ([0-9.]+) us", re.M)


def full_graphs(txt):
    """per-graph op counts for complete ub512 Inkling MoE graphs (48 gate/up + 48 down MMID). Drafter / decode / partial graphs skipped."""
    gs = []
    for part in txt.split("Vulkan Timings:")[1:]:
        d = Counter()
        for op, n, _ in OP.findall(part.split("Total time:")[0]):
            d[op.strip()] += int(n)
        k23 = sum(n for op, n in d.items() if (m := MM.match(op)) and m.group(1) == "2304")
        k11 = sum(n for op, n in d.items() if (m := MM.match(op)) and m.group(1) == "1152")
        if k23 or k11:
            if k23 == k11 == 48:
                gs.append(d)
    return gs


# ---- level 0
if st.get("void"):
    VOID += ["status: %s" % st["void"]]
argv_src = (st.get("studio") or {}).get("source", "?")
G["argv_source"] = argv_src

# ---- ops
ops = st.get("ops") or {}
G["ops"] = bool(ops) and all(v.get("ok") for v in ops.values()) and len(ops) == 2
if not G["ops"]:
    VOID.append("ops SITU 0/1 not both 8/8 passing: %s" % {k: (v.get("passed"), v.get("target_ok"), v.get("target_unsupported")) for k, v in ops.items()})

# ---- logger engagement
off_g, on_g = full_graphs(rd(os.path.join(OUT, "srv_logger_OFF.log"))), full_graphs(rd(os.path.join(OUT, "srv_logger_ON.log")))
G["logger_full_graphs"] = [len(off_g), len(on_g)]
ok = bool(off_g) and len(off_g) == len(on_g) and all(g["SITU SCALE"] == 0 for g in off_g) and all(g["SITU SCALE"] == 48 for g in on_g)
deltas = {}
if ok:
    for op, per in (("MUL", 2), ("SCALE", 4), ("TANH", 2), ("SIGMOID", 1)):
        x = sum(g[op] for g in off_g) - sum(g[op] for g in on_g)
        deltas[op] = [x, per * 48 * len(off_g)]
        ok = ok and x == per * 48 * len(off_g)
G["eng_hits"] = ok
G["eng_deltas"] = deltas
if not ok:
    VOID.append("engagement: logger OFF/ON full graphs %s, SITU per ON graph %s, deltas %s" %
                (G["logger_full_graphs"], sorted({g["SITU SCALE"] for g in on_g}), deltas))

# ---- per-launch engagement line, threads, compute buffers
LINE = re.compile(r"ggml_vulkan: GGML_VK_SITU=(\S+) -> fused SiTU (enabled|off) on (.*?) \(amd=(\d) uma=(\d) devices=(\d+)\)")
THR = re.compile(r"n_threads = (\d+)")
BUF = re.compile(r"Vulkan0 compute buffer size =\s+([0-9.]+) MiB")
launch = {}
for f in sorted(glob.glob(os.path.join(OUT, "srv_*.log"))):
    tag = os.path.basename(f)[4:-4]
    txt = rd(f)
    m = LINE.findall(txt)
    launch[tag] = {"line": m[0] if m else None, "threads": sorted(set(THR.findall(txt))), "buf": round(sum(float(x) for x in BUF.findall(txt)), 2)}
bad_line = []
for tag, v in launch.items():
    arm = tag.split("_r")[0] if "_r" in tag else tag.replace("logger_", "")
    if arm == "ON" and not (v["line"] and v["line"][0] == "1" and v["line"][1] == "enabled"):
        bad_line.append((tag, v["line"]))
    if arm in ("OFF", "OFF_aa") and v["line"]:
        bad_line.append((tag, v["line"]))
    if arm == "KILL0" and not (v["line"] and v["line"][0] == "0" and v["line"][1] == "off"):
        bad_line.append((tag, v["line"]))
G["eng_line"] = not bad_line
if bad_line:
    VOID.append("engagement line wrong: %s" % bad_line[:6])
thr = {t: v["threads"] for t, v in launch.items()}
# each launch logs the target's n_threads and the draft's (1 when every draft layer is offloaded): compare per-launch sets
G["threads"] = sorted({x for v in thr.values() for x in v})
if len({tuple(sorted(set(v))) for v in thr.values()}) > 1:
    VOID.append("n_threads differs between launches: %s" % thr)
if not G["threads"]:
    INFO.append("n_threads not found in server logs")

# ---- bench rows
rows = [r for r in st.get("bench_rows", []) if not r.get("error")]
errs = [(r["arm"], r["round"], r["error"]) for r in st.get("bench_rows", []) if r.get("error")]
if errs:
    VOID.append("launch errors: %s" % errs[:4])
by = {}
for r in rows:
    by.setdefault(r["round"], {})[r["arm"]] = r
full = {k: v for k, v in by.items() if all(a in v for a in ("OFF", "ON", "OFF_aa"))}
G["rounds_complete"] = len(full)
if len(full) < 2:
    VOID.append("only %d complete rounds" % len(full))


def cell(r, c):
    if c == "pp8k":
        v = [x["tps"] for x in r.get("pp8k", []) if x.get("tps")]
        return stt.median(v) if v else None
    return (r.get(c) or {}).get("tps")


speed = {}
for c in ("pp8k", "d0", "d16k"):
    on = [cell(v["ON"], c) / cell(v["OFF"], c) for v in full.values() if cell(v["ON"], c) and cell(v["OFF"], c)]
    aa = [cell(v["OFF_aa"], c) / cell(v["OFF"], c) for v in full.values() if cell(v["OFF_aa"], c) and cell(v["OFF"], c)]
    band = max(abs(x - 1) for x in aa) if aa else None
    speed[c] = {"on_ratio": [round(x, 4) for x in on], "aa_ratio": [round(x, 4) for x in aa], "aa_band": round(band, 4) if band is not None else None,
                "on_median": round(stt.median(on), 4) if on else None,
                "tps": {a: [round(cell(v[a], c), 2) for v in full.values() if cell(v[a], c)] for a in ("OFF", "ON", "OFF_aa")}}
    if band is None or not on:
        VOID.append("%s: no paired data" % c); continue
    if band > 0.02:
        VOID.append("%s A/A band %.2f%% > 2%% (BADHOST)" % (c, 100 * band)); continue
    med = stt.median(on)
    if c == "pp8k":
        need = max(band, 0.015)
        speed[c]["gate"] = "gain %.2f%% > %.2f%%" % (100 * (med - 1), 100 * need)
        if med - 1 <= need:
            FAIL.append("pp8k gain %.2f%% <= max(A/A %.2f%%, 1.5%%)" % (100 * (med - 1), 100 * band))
    else:
        floor = 1 - max(band, 0.01)
        speed[c]["gate"] = "ratio %.4f >= %.4f" % (med, floor)
        if med < floor:
            FAIL.append("%s decode ratio %.4f < %.4f" % (c, med, floor))
G["speed"] = speed

# ---- text identity
text_bad, aa_bad = [], []
for k, v in full.items():
    o = v["OFF"].get("ident") or {}
    for p in o:
        if (v["ON"].get("ident") or {}).get(p, {}).get("md5") != o[p]["md5"]:
            text_bad.append((k, p))
        if (v["OFF_aa"].get("ident") or {}).get(p, {}).get("md5") != o[p]["md5"]:
            aa_bad.append((k, p))
    if not o:
        text_bad.append((k, "no ident"))
G["text_identical"] = not text_bad
G["text_aa_identical"] = not aa_bad
if aa_bad:
    VOID.append("OFF_aa text differs from OFF (nondeterministic host): %s" % aa_bad[:6])
elif text_bad:
    FAIL.append("ON text differs from OFF: %s" % text_bad[:6])

# ---- KLD
kl = {}
for arm in ("ON", "OFF_aa"):
    txt = rd(os.path.join(OUT, "kld_%s.log" % arm))
    mk = re.search(r"^Mean\s+KLD:\s+([-0-9.e]+)", txt, re.M)
    tp = re.search(r"^Same top p:\s+([0-9.]+)", txt, re.M)
    kl[arm] = {"mean_kld": float(mk.group(1)) if mk else None, "same_top_p": float(tp.group(1)) if tp else None}
G["kld"] = kl
if kl["ON"]["mean_kld"] is None or kl["OFF_aa"]["mean_kld"] is None:
    VOID.append("KLD missing: %s" % kl)
elif kl["ON"]["mean_kld"] > max(kl["OFF_aa"]["mean_kld"], 0.0) + 1e-4:
    FAIL.append("KLD ON %.6f > A/A %.6f + 1e-4" % (kl["ON"]["mean_kld"], kl["OFF_aa"]["mean_kld"]))

# ---- compute buffers
bufbad = []
for k, v in full.items():
    b_on, b_off = launch.get("ON_r%d" % k, {}).get("buf"), launch.get("OFF_r%d" % k, {}).get("buf")
    if b_on is None or b_off is None or not b_off:
        INFO.append("round %d: compute buffer lines missing" % k); continue
    if b_on > b_off + 1.0:
        bufbad.append((k, b_off, b_on))
G["compute_buf_MiB"] = {t: v["buf"] for t, v in launch.items()}
if bufbad:
    FAIL.append("compute buffer grew (round, off, on): %s" % bufbad)

verdict = "VOID" if VOID else ("FAIL" if FAIL else "PASS")
tag = verdict + (" ARGV=fallback" if argv_src != "studio" else "")
res = {"verdict": verdict, "tag": tag, "void": VOID, "fail": FAIL, "info": INFO, "gates": G}
json.dump(res, open(os.path.join(OUT, "gates.json"), "w", encoding="utf-8"), indent=1)
L = ["# row 124 GGML_VK_SITU Studio llama-server A/A, %s gfx1151 (%s + situ_v2.patch)" % (st.get("os"), st.get("tag")), "",
     "verdict: **%s**" % tag, ""]
L += ["VOID: %s" % x for x in VOID] + ["FAIL: %s" % x for x in FAIL] + ["info: %s" % x for x in INFO]
L += ["", "argv (%s): `%s`" % (argv_src, " ".join((st.get("studio") or {}).get("tail", []))),
      "studio: %s" % (st.get("studio") or {}).get("studio_commit", "-"), "threads: %s" % G["threads"],
      "engagement: logger full graphs OFF/ON %s, deltas %s, per-launch line ok=%s" % (G["logger_full_graphs"], G["eng_deltas"], G["eng_line"]),
      "text identical ON=OFF: %s, OFF_aa=OFF: %s; KLD %s" % (G["text_identical"], G["text_aa_identical"], kl), "",
      "| cell | OFF tok/s | ON tok/s | OFF_aa tok/s | ON/OFF per round | A/A per round | A/A band | gate |", "|---|---|---|---|---|---|---|---|"]
for c, s in speed.items():
    L.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (c, s["tps"]["OFF"], s["tps"]["ON"], s["tps"]["OFF_aa"], s["on_ratio"], s["aa_ratio"],
                                                         s["aa_band"], s.get("gate", "-")))
L += ["", "compute buffers MiB per launch: %s" % G["compute_buf_MiB"]]
open(os.path.join(OUT, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
open(os.path.join(OUT, "VERDICT.txt"), "w", encoding="utf-8").write(tag + "\n")
print("\n".join(L))
sys.exit({"PASS": 0, "FAIL": 1, "VOID": 2}[verdict])
