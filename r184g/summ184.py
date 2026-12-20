#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ184.py OUT                 : SUMMARY184.md + verdict184.json for the o1 r151 kit C (row 184, a1 r39 39-hip-listed-flags).
   summ184.py --cap OUT CELL      : capture gate of one cell -> OUT/cap/<cell>_gate.json; prints PASS|<state>, exit 0 / 3.

Arms: stock (patched Studio, UNSLOTH_HIP_LISTED_FLAGS unset) / flag (=1) / stock_aa (A/A); mainflag = unpatched main with =1 (control,
capture only). Studio's PyTorch is hidden in every capture (cap184.py "torch" record).

Rules (gate style of summ149a.py)
- Capture gate (per cell): every capture must have an argv and torch_hidden=True (else VOID-TORCH: the premise of the row is a Studio
  without ROCm torch). stock and flag argv identical (else VOID-ARGV). Expected pins: Gemma-4 (g26) GGML_CUDA_INPUT_BATCH=1 +
  GGML_CUDA_MOE_SCALE_REDUCE=1; Qwen4 (q4iq3) GGML_CUDA_INPUT_BATCH=1 only (#680 is Gemma-only in Studio). Pins already in stock =
  ALREADY_PINNED (premise gone, nothing to time). Flag env lacking an expected pin = NOT_ENGAGED. flag env differing from stock by
  anything but the expected pins = VOID-ENV_EXTRA. mainflag carrying a pin = CONTROL_FAIL (the unpatched tree must ignore the switch).
- Engagement pass (eng/, 1 launch per arm, GGML_CUDA_INPUT_BATCH_STATS=1 on both): the spawned env is the engagement proof. Library
  lines are recorded: SR = "runs inside the expert reduction (GGML_CUDA_MOE_SCALE_REDUCE=1)" (fusion.cu, Gemma prompt >= 32 tokens),
  IB = "input batches, ... inputs" (input-batch.cu stats, every 1024 batches). A line in stock = VOID-LEAK. An expected SR line
  missing in flag = NOT_ENGAGED (the env reached a library that did not take the path). A missing IB line is a note only (the stats
  line needs 1024 batches).
- Text: #589 and #680 are bit-exact by construction (#589 copies the same bytes in one batch; #680 applies the same scale inside
  the reduction, "same bits", moe-scale-reduce.cuh; Studio's #24076 comment: "both bit-exact"), so the gate is md5 identity: on
  every stable cell (stock md5 == stock_aa md5) flag must match, else MD5_MISMATCH (FAIL). Under 80% stable cells = VOID-TEXT.
- A/A: band(s) = max over rounds |stock_aa/stock - 1|; any scen band > 2% = BADHOST (cell VOID, rerun on a quieter pod).
- Speed: r(s) = median over rounds of flag/stock (paired by round), server timings (prompt_per_second for pp8k, predicted_per_second
  for d0 / chat). REGRESS if any r(s) < 1 - max(1%, band(s)). PROMOTE if some scen has r(s) - 1 >= 3% + band(s); RIDER if some scen
  has r(s) - 1 >= max(1%, band(s)); else NO_GAIN."""
import json, os, re, statistics as st, sys

SCENS = ("pp8k", "d0", "chat")
IB, SR = "GGML_CUDA_INPUT_BATCH", "GGML_CUDA_MOE_SCALE_REDUCE"
EXPECT = {"g26": {IB: "1", SR: "1"}, "q4iq3": {IB: "1"}}
NAME = {"g26": "Gemma-4-26B-A4B UD-Q4_K_XL ", "q4iq3": "Qwen4-35B-A3B UD-IQ3_XXS"}
RX_SR = re.compile(r"runs inside the expert reduction \(GGML_CUDA_MOE_SCALE_REDUCE=1\)")
RX_IB = re.compile(r"input_batch\w*: \d+ input batches, \d+ inputs")
KEEP = ("GGML_", "LLAMA_", "HIP_", "HSA_", "ROCR_")


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def rows_of(d):
    out = []
    p = os.path.join(d, "rows.jsonl")
    if os.path.exists(p):
        for ln in open(p):
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass
    return out


def metric(rows):
    v, sha, chat = {}, {}, {}
    for r in rows:
        a, rd, s = r.get("arm"), r.get("round"), r.get("scen")
        if r.get("status") != "ok":
            continue
        sha[(a, rd, s, r.get("turn", 0))] = r.get("sha")
        pp = r.get("srv_pp") or r.get("pp")
        dec = r.get("srv_dec") or r.get("dec")
        if s and s.startswith("pp"):
            if pp:
                v[(a, rd, s)] = pp
        elif s == "chat":
            if dec:
                chat.setdefault((a, rd), []).append(dec)
        elif dec:
            v[(a, rd, s)] = dec
    for (a, rd), xs in chat.items():
        v[(a, rd, "chat")] = sum(xs) / len(xs)
    return v, sha


def ratio(v, arm, ref, scen, rounds):
    xs = [v[(arm, r, scen)] / v[(ref, r, scen)] for r in rounds if (arm, r, scen) in v and (ref, r, scen) in v and v[(ref, r, scen)]]
    return st.median(xs) if xs else None


def f3(x):
    return "-" if x is None else "%.3f" % x


def penv(cap):
    return {k: v for k, v in ((cap or {}).get("env_added") or {}).items() if k.startswith(KEEP)}


def clean(argv):
    drop = {"--port": 1, "--host": 1, "--alias": 1, "--api-key": 1, "--api-key-file": 1, "--slot-save-path": 1, "--video-ffmpeg-dir": 1}
    a, out, i = list(argv or [])[1:], [], 0
    while i < len(a):
        if a[i] in drop:
            i += 1 + drop[a[i]]; continue
        out.append(a[i]); i += 1
    return out


def same_argv(a, b, tol=0.05):
    """argv equality after clean(): --cache-ram values within tol (relative) count as equal (Studio sizes it from live free RAM,
    which drifts between captures); every other token must match. The timed arms all launch from the stock argv anyway."""
    if len(a) != len(b):
        return False
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if i > 0 and a[i - 1] == "--cache-ram" and b[i - 1] == "--cache-ram":
            try:
                fx, fy = float(x), float(y)
                if abs(fx - fy) <= tol * max(abs(fx), abs(fy), 1.0):
                    continue
            except ValueError:
                pass
        return False
    return True


def cap_gate(o, cell):
    c = {s: jl(os.path.join(o, "cap", "%s_%s.json" % (cell, s))) for s in ("stock", "flag", "mainflag")}
    exp = EXPECT.get(cell, {IB: "1"})
    g = {"cell": cell, "expected": exp, "torch": {s: (x or {}).get("torch", {}).get("torch_hidden") for s, x in c.items()}}
    es, ef, em = penv(c["stock"]), penv(c["flag"]), penv(c["mainflag"])
    g["pins"] = {s: sorted(k for k in e if k in (IB, SR)) for s, e in (("stock", es), ("flag", ef), ("mainflag", em))}
    g["env_diff"] = sorted("%s=%s" % kv for kv in set(ef.items()) ^ set(es.items()))
    g["studio_log"] = {}
    for s in c:
        lp = os.path.join(o, "cap", "%s_%s.log" % (cell, s))
        if os.path.exists(lp):
            g["studio_log"][s] = [ln.strip()[-200:] for ln in open(lp, errors="replace")
                                  if "ROCm pins" in ln or "--list-devices (no ROCm PyTorch)" in ln][:4]
    if not c["stock"] or not c["flag"] or not c["stock"].get("argv") or not c["flag"].get("argv"):
        g["state"], g["why"] = "VOID-CAPTURE", "stock/flag capture missing or without argv: %s" % (
            (c["stock"] or {}).get("err") or (c["flag"] or {}).get("err") or "no json")
    elif not all(g["torch"][s] for s in ("stock", "flag")) or (c["mainflag"] and not g["torch"]["mainflag"]):
        g["state"], g["why"] = "VOID-TORCH", "torch not hidden: %s" % {s: (x or {}).get("torch") for s, x in c.items() if x}
    elif not same_argv(clean(c["stock"]["argv"]), clean(c["flag"]["argv"])):
        g["state"], g["why"] = "VOID-ARGV", "stock and flag argv differ (beyond --cache-ram within 5%%): %s" % [
            (x, y) for x, y in zip(clean(c["stock"]["argv"]), clean(c["flag"]["argv"])) if x != y][:6]
    elif any(k in es for k in exp):
        g["state"], g["why"] = "ALREADY_PINNED", "stock already carries %s (Studio found the arch some other way)" % g["pins"]["stock"]
    elif any(ef.get(k) != v for k, v in exp.items()):
        g["state"], g["why"] = "NOT_ENGAGED", "flag env lacks %s (pins %s)" % (sorted(k for k, v in exp.items() if ef.get(k) != v),
                                                                             g["pins"]["flag"])
    elif set(ef.items()) ^ set(es.items()) != set(exp.items()):
        g["state"], g["why"] = "VOID-ENV_EXTRA", "flag vs stock env differ beyond the pins: %s" % g["env_diff"]
    elif c["mainflag"] is not None and any(k in em for k in (IB, SR)):
        g["state"], g["why"] = "CONTROL_FAIL", "unpatched main with the switch set carries %s" % g["pins"]["mainflag"]
    else:
        g["state"], g["why"] = "PASS", "flag adds %s, stock none, argv identical (--cache-ram within 5%%), torch hidden" % ",".join(sorted(exp))
    if c["mainflag"] is None:
        g["why"] += " (no mainflag control capture)"
    return g


def eng_gate(o, cell, exp):
    d = os.path.join(o, cell + "_eng")
    t = {a: (open(os.path.join(d, "srv_%s_r0.log" % a), errors="replace").read() if os.path.exists(os.path.join(d, "srv_%s_r0.log" % a))
             else None) for a in ("stock", "flag")}
    if t["flag"] is None or t["stock"] is None:
        return "NO_LOG", "engagement pass logs missing", {}
    seen = {a: {"SR": bool(RX_SR.search(x)), "IB": bool(RX_IB.search(x))} for a, x in t.items()}
    if seen["stock"]["SR"] or seen["stock"]["IB"]:
        return "VOID-LEAK", "stock logs a pin line %s" % seen["stock"], seen
    if SR in exp and not seen["flag"]["SR"]:
        return "NOT_ENGAGED", "flag has GGML_CUDA_MOE_SCALE_REDUCE=1 but no fusion.cu line", seen
    note = "" if seen["flag"]["IB"] else " (no IB stats line: fewer than 1024 batches or HIP path not taken; env is the proof)"
    return "ENGAGED", "lines %s%s" % ("+".join(k for k, v in seen["flag"].items() if v) or "none", note), seen


def matrix(o, cell, out):
    d = os.path.join(o, cell)
    rows = rows_of(d)
    if not rows:
        return "NOT RUN", "no matrix rows", {}
    v, sha = metric(rows)
    rounds = sorted({r.get("round") for r in rows if r.get("status") == "ok"})
    scens = [s for s in SCENS if any(k[2] == s for k in v)]
    if not scens or not any(k[0] == "stock_aa" for k in v):
        return "VOID", "no stock / stock_aa rows", {}
    band = {s: max([abs(v[("stock_aa", r, s)] / v[("stock", r, s)] - 1) for r in rounds
                    if ("stock_aa", r, s) in v and ("stock", r, s) in v] or [9]) for s in scens}
    rs = {s: ratio(v, "flag", "stock", s, rounds) for s in scens}
    raa = {s: ratio(v, "stock_aa", "stock", s, rounds) for s in scens}
    stable = [k for k in sha if k[0] == "stock" and sha.get(("stock_aa",) + k[1:]) == sha[k]]
    allS = [k for k in sha if k[0] == "stock"]
    frac = len(stable) / max(1, len(allS))
    ndiff = sum(1 for k in stable if ("flag",) + k[1:] in sha and sha[("flag",) + k[1:]] != sha[k])
    nmiss = sum(1 for k in stable if ("flag",) + k[1:] not in sha)
    out.append("band: " + " ".join("%s %.2f%%" % (s, 100 * band[s]) for s in scens) + "; rounds %s; stable text cells %d/%d; "
               "flag differs on %d, missing %d" % (rounds, len(stable), len(allS), ndiff, nmiss))
    out.append("| arm | " + " | ".join(scens) + " |")
    out.append("|---|" + "---|" * len(scens))
    out.append("| stock_aa / stock | " + " | ".join(f3(raa[s]) for s in scens) + " |")
    out.append("| flag / stock | " + " | ".join(f3(rs[s]) for s in scens) + " |")
    info = {"band": band, "ratio": rs, "aa": raa, "stable": len(stable), "cells": len(allS), "md5_diff": ndiff}
    noisy = [s for s in scens if band[s] > 0.02]
    if noisy:
        return "BADHOST", "A/A band > 2%% on %s" % ",".join(noisy), info
    if frac < 0.8:
        return "VOID-TEXT", "only %.0f%% of stock cells stable vs stock_aa" % (100 * frac), info
    if ndiff:
        return "MD5_MISMATCH", "%d stable cells differ from stock (both pins are bit-exact by construction)" % ndiff, info
    if any(rs[s] is None for s in scens):
        return "VOID", "flag rows missing on %s" % [s for s in scens if rs[s] is None], info
    reg = [s for s in scens if rs[s] < 1 - max(0.01, band[s])]
    if reg:
        return "REGRESS", "below 1 - max(1%%, band) on %s" % ",".join("%s %s" % (s, f3(rs[s])) for s in reg), info
    pro = [s for s in scens if rs[s] - 1 >= 0.03 + band[s]]
    rid = [s for s in scens if rs[s] - 1 >= max(0.01, band[s])]
    if pro:
        return "PROMOTE", ">= 3%% + band on %s" % ",".join("%s %s" % (s, f3(rs[s])) for s in pro), info
    if rid:
        return "RIDER", ">= max(1%%, band) on %s" % ",".join("%s %s" % (s, f3(rs[s])) for s in rid), info
    return "NO_GAIN", "best %s" % max(scens, key=lambda s: rs[s]) + " " + f3(max(rs.values())), info


def cell_verdict(o, cell):
    out = ["\n### %s: %s" % (cell, NAME.get(cell, cell))]
    g = jl(os.path.join(o, "cap", cell + "_gate.json")) or cap_gate(o, cell)
    out.append("capture: %s - %s; pins stock %s flag %s mainflag %s; torch hidden %s" % (
        g["state"], g["why"], g["pins"]["stock"], g["pins"]["flag"], g["pins"]["mainflag"], g["torch"]))
    if g["state"] != "PASS":
        return out, (cell, g["state"], g["why"], {})
    es, why_e, seen = eng_gate(o, cell, g["expected"])
    out.append("engagement pass: %s - %s" % (es, why_e))
    if es in ("VOID-LEAK", "NOT_ENGAGED"):
        return out, (cell, es, why_e, {})
    vd, why, info = matrix(o, cell, out)
    if es == "NO_LOG" and vd in ("PROMOTE", "RIDER"):
        why += " (engagement pass logs missing: env-only engagement)"
    out.append("VERDICT %s: %s - %s" % (cell, vd, why))
    return out, (cell, vd, why, info)


def main():
    a = sys.argv[1:]
    if a and a[0] == "--cap":
        o, cell = a[1], a[2]
        g = cap_gate(o, cell)
        json.dump(g, open(os.path.join(o, "cap", cell + "_gate.json"), "w"), indent=1)
        print(g["state"] if g["state"] == "PASS" else "%s %s" % (g["state"], g["why"]))
        sys.exit(0 if g["state"] == "PASS" else 3)
    o = a[0]
    cells = [c for c in ("g26", "q4iq3") if os.path.exists(os.path.join(o, "cap", c + "_stock.json"))
             or os.path.exists(os.path.join(o, "cap", c + "_gate.json"))]
    lines = ["# o1 r151 kit C: row 184 (a1 r39 39-hip-listed-flags, UNSLOTH_HIP_LISTED_FLAGS=1), " + os.environ.get("GPU_LABEL", "RX 9060 XT") + ", Studio torch hidden"]
    meta = jl(os.path.join(o, "meta.json")) or {}
    if meta:
        lines.append("pod: %s | studio %s | bin %s | devices: %s" % (meta.get("host", "?"), meta.get("studio", "?"), meta.get("bin", "?"),
                                                                    meta.get("devices", "?")))
    for c in meta.get("skipped", []):
        lines.append("\n### %s: SKIPPED (%s)" % (c[0], c[1]))
    verd = []
    for c in cells:
        out, v = cell_verdict(o, c)
        lines += out; verd.append(v)
    if not verd:
        lines.append("VERDICT row184: NOT RUN (no capture)")
    order = ["PROMOTE", "RIDER", "NO_GAIN", "REGRESS", "MD5_MISMATCH", "NOT_ENGAGED", "ALREADY_PINNED"]
    best = sorted(verd, key=lambda x: order.index(x[1]) if x[1] in order else 99)
    if verd:
        lines.append("\nVERDICT row184: " + "; ".join("%s %s" % (c, vd) for c, vd, _, _ in verd) +
                     (" -> overall %s" % best[0][1] if best else ""))
    open(os.path.join(o, "SUMMARY184.md"), "w").write("\n".join(lines) + "\n")
    json.dump([{"cell": c, "verdict": vd, "why": why, "info": {k: v for k, v in info.items()}} for c, vd, why, info in verd],
              open(os.path.join(o, "verdict184.json"), "w"), indent=1, default=str)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
