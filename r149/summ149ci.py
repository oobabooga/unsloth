#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ149ci.py OUT_DIR [OUT_DIR2 ...] | --selftest : verdicts for the o1 r149 gfx1151 AMD CI legs (r149ci.py out/r149_status.json).

Definitions (per cell; tps = server timings, decode for d0/d16k/d64k, prompt for pp8k):
  eff(X, sc)  = median over rounds of X_r / S_r - 1 (paired by round; rounds where either is missing are skipped)
  band        = max over the cell's target scenarios of |eff(S_aa)| (e3 has no S_aa: the A/A probe spread, floor 1%)
  g(X)        = geomean over the target scenarios of (1 + eff) - 1      (q38: d16k d64k; q4, ink: d0 d16k; e3: d0)
Gates (any one voids or fails the arm):
  BADHOST     A/A probe d0 spread > 2%: timing verdicts NOT_RUN (ops and KLD still judged)
  NOISY       band > 2%: the cell's timing verdicts are excluded
  ENG_MISS    an arm's switch printed no engagement line in a matrix launch (arms whose eng pass printed nothing are left out
              of the matrix by the driver and listed INERT; SH / M8SH are expected INERT on gfx1151, E3 is a control)
  ENG_LEAK    an engagement line in a launch that does not set that switch (S / S_aa leak voids the whole cell)
  OPS_FAIL    test-backend-ops for the arm's switch has failures S does not have, or ran 0 cases
  TEXT_FAIL   md5 judge (q4, e3): a d0/d16k/ident md5 differs from S in a round where S and S_aa agree
  KLD_FAIL    kld judge (text diff reported only): q38 FA: KLD(FA) > KLD(S_aa) + 1e-3 or same-top-p more than 0.5 pp below
              S_aa's (-c 16384 -ub 8, 1 chunk); ink NV: KLD > 1e-3 or > S_aa + 1e-3. KLD_VOID: missing, or no engagement line in the run
Verdicts: PROMOTE g >= 3 + band; RIDER g >= max(1, band); REGRESS any target sc < -max(1, band) or pp8k < -max(2, band); else NEUTRAL.
Control e3 (148a): CONTROL_OK = no MTP-experts placement line, text == S, |eff d0| <= max(1, band); else CONTROL_ENGAGED / CONTROL_TEXT_FAIL.
Item lines: 16c = q38 FA, 16a = q4 M4 / M8 (+ SH / M8SH status), 16b = ink NV (timing + KLD), 148a = e3 E3.
"""
import json, math, os, statistics as stt, sys

E_MOE, E_SH, E_FA, E_NV, E_E3 = ("GGML_HIP_MMVQ_MOE_UNROLL", "GGML_HIP_MMVQ_RDNA3_SHORT", "GGML_HIP_FA_GQA_PAD", "GGML_VK_NVFP4_MMVQ",
                                 "LLAMA_MTP_EXPERTS_DEVICE")
ARM_ENV = {"S": {}, "S_aa": {}, "M4": {E_MOE: "4"}, "M8": {E_MOE: "8"}, "SH": {E_SH: "1"}, "M8SH": {E_MOE: "8", E_SH: "1"},
           "FA": {E_FA: "1"}, "NV": {E_NV: "1"}, "E3": {E_E3: "3"}}
ARM_SW = {k: list(v) for k, v in ARM_ENV.items()}
TARGET = {"q38": ["d16k", "d64k"], "q4": ["d0", "d16k"], "ink": ["d0", "d16k"], "e3": ["d0"]}
JUDGE = {"q38": "kld", "q4": "md5", "ink": "kld", "e3": "md5"}
ITEM = {"q38": [("16c", "FA")], "q4": [("16a", "M4"), ("16a", "M8"), ("16a", "SH"), ("16a", "M8SH")], "ink": [("16b", "NV")],
        "e3": [("148a", "E3")]}
EXPECT_INERT = {"SH": "RDNA3_SHORT acts on RDNA3_0 / RDNA4 only (gfx1151 = RDNA3.5)",
                "M8SH": "SH part inert on gfx1151; M8 alone covers it"}


def tps(row, sc):
    v = row.get(sc) or {}
    return v.get("tps")


def eff(rows, arm, sc):
    by = {}
    for r in rows:
        if r.get("error"):
            continue
        by.setdefault(r["round"], {})[r["arm"]] = r
    rat = []
    for rd, d in by.items():
        if arm in d and "S" in d and tps(d[arm], sc) and tps(d["S"], sc):
            rat.append(tps(d[arm], sc) / tps(d["S"], sc) - 1)
    return stt.median(rat) * 100 if rat else None


def md5s(row):
    out = {sc: (row.get(sc) or {}).get("md5") for sc in ("d0", "d16k", "d64k")}
    out.update({"ident:" + k: v for k, v in (row.get("ident") or {}).items()})
    return {k: v for k, v in out.items() if v}


def text_check(rows, arm):
    by = {}
    for r in rows:
        if not r.get("error"):
            by.setdefault(r["round"], {})[r["arm"]] = r
    diff, compared, unstable = [], 0, 0
    for rd, d in sorted(by.items()):
        if arm not in d or "S" not in d:
            continue
        s, x = md5s(d["S"]), md5s(d[arm])
        aa = md5s(d["S_aa"]) if "S_aa" in d else None
        for k, v in s.items():
            if aa is not None and aa.get(k) not in (None, v):
                unstable += 1; continue
            if k in x:
                compared += 1
                if x[k] != v:
                    diff.append("r%d:%s" % (rd, k))
    return diff, compared, unstable


def judge_cell(c, st, cell_rows):
    res = {"cell": c, "arms": {}, "notes": []}
    eng = (st.get("eng") or {}).get(c, {})
    keep = eng.get("matrix_arms") or sorted({r["arm"] for r in cell_rows})
    tg = TARGET[c]
    aa_probe = (st.get("aa") or {}).get("spread_pct")
    if c == "e3":
        band = max(1.0, aa_probe or 0.0)
    else:
        bands = [abs(e) for e in (eff(cell_rows, "S_aa", sc) for sc in tg) if e is not None]
        band = max(bands) if bands else None
    res["band"] = band
    noisy = band is None or band > 2.0
    if band is None:
        res["notes"].append("no S_aa pairs: band unknown")
    leak_cell = [r["tag"] for r in cell_rows if r["arm"] in ("S", "S_aa") and any(v > 0 for v in (r.get("eng") or {}).values())]
    leak_cell += ["eng:S"] if any(v > 0 for v in (eng.get("S", {}).get("lines") or {}).values()) else []
    if leak_cell:
        res["notes"].append("ENG_LEAK in S/S_aa: %s (cell VOID)" % leak_cell[:5])
    ops = st.get("ops") or {}
    for arm in ARM_SW:
        if arm in ("S", "S_aa") or not any(a == arm for _, a in ITEM.get(c, [])):
            continue
        a = {"gates": []}
        if arm not in keep:
            lines = (eng.get(arm) or {}).get("lines")
            if lines is None:
                a["verdict"] = "NOT_RUN"
            else:
                a["verdict"] = "INERT"
                a["why"] = EXPECT_INERT.get(arm, "no engagement line in the eng pass (UNEXPECTED: check the gate)")
            res["arms"][arm] = a
            continue
        rows = [r for r in cell_rows if r["arm"] == arm]
        sws = ARM_SW[arm]
        for r in rows:
            ln = r.get("eng") or {}
            if c != "e3" and any(ln.get(sw, 0) == 0 for sw in sws) and not r.get("error"):
                a["gates"].append("ENG_MISS %s" % r["tag"])
            if any(v > 0 for sw, v in ln.items() if sw not in sws):
                a["gates"].append("ENG_LEAK %s" % r["tag"])
        for key, o in ops.items():
            sw, val = key.split(" ")[0].split("=", 1)
            if ARM_ENV[arm].get(sw) == val and not o.get("ok_gate"):
                a["gates"].append("OPS_FAIL %s (new fails %s, ON ok %s)" % (key, len(o.get("new_fail") or []), (o.get("ON") or {}).get("ok")))
        if JUDGE[c] == "md5":
            diff, n, uns = text_check(cell_rows, arm)
            a["text"] = {"compared": n, "differ": diff[:10], "unstable": uns}
            if diff:
                a["gates"].append("TEXT_FAIL %s" % diff[:4])
            if n == 0 and rows:
                a["gates"].append("TEXT_VOID (nothing compared)")
        else:
            diff, n, uns = text_check(cell_rows, arm)
            a["text"] = {"compared": n, "differ": diff[:10], "unstable": uns, "note": "not bit-exact by design: KLD judges"}
            k = (st.get("kld") or {}).get(c) or {}
            nv, aa = (k.get(arm) or {}), (k.get("S_aa") or {})
            a["kld"] = {arm: nv.get("mean_kld"), "S_aa": aa.get("mean_kld"), "same_top_p": nv.get("same_top_p"),
                        "same_top_p_aa": aa.get("same_top_p"), "engaged": nv.get("engaged")}
            if nv.get("mean_kld") is None or aa.get("mean_kld") is None:
                a["gates"].append("KLD_VOID (missing)")
            elif not nv.get("engaged"):
                a["gates"].append("KLD_VOID (%s line absent in the KLD run)" % arm)
            elif c == "q38" and (nv["mean_kld"] > max(aa["mean_kld"], 0.0) + 1e-3 or
                                 (nv.get("same_top_p") is not None and aa.get("same_top_p") is not None
                                  and nv["same_top_p"] < aa["same_top_p"] - 0.5)):
                a["gates"].append("KLD_FAIL %.6f (S_aa %.6f), same top p %s vs %s" % (nv["mean_kld"], aa["mean_kld"], nv.get("same_top_p"),
                                                                                       aa.get("same_top_p")))
            elif c != "q38" and (nv["mean_kld"] > 1e-3 or nv["mean_kld"] > max(aa["mean_kld"], 0.0) + 1e-3):
                a["gates"].append("KLD_FAIL %.6f (S_aa %.6f)" % (nv["mean_kld"], aa["mean_kld"]))
        e = {sc: eff(cell_rows, arm, sc) for sc in ("pp8k", "d0", "d16k", "d64k")}
        a["eff"] = {k: (round(v, 2) if v is not None else None) for k, v in e.items()}
        tv = [e[sc] for sc in tg if e[sc] is not None]
        g = (math.prod(1 + x / 100 for x in tv) ** (1 / len(tv)) - 1) * 100 if tv else None
        a["g"] = round(g, 2) if g is not None else None
        if c == "e3":
            ln = sum((r.get("eng") or {}).get(E_E3, 0) for r in rows) + ((eng.get("E3") or {}).get("lines") or {}).get(E_E3, 0)
            tf = [x for x in a["gates"] if x.startswith(("TEXT_FAIL", "ENG_LEAK", "OPS_FAIL"))]
            if not rows:
                a["verdict"] = "NOT_RUN"
            elif tf:
                a["verdict"] = "CONTROL_TEXT_FAIL" if any(x.startswith("TEXT_FAIL") for x in tf) else "CONTROL_VOID"
            elif ln > 0:
                a["verdict"] = "CONTROL_ENGAGED"; a["why"] = "MTP-experts placement line printed %d times on gfx1151 (read the srv log)" % ln
            elif g is not None and abs(g) > max(1.0, band):
                a["verdict"] = "CONTROL_DRIFT"
            else:
                a["verdict"] = "CONTROL_OK"
            res["arms"][arm] = a
            continue
        if not rows:
            a["verdict"] = "NOT_RUN"
        elif leak_cell or any(x.startswith(("ENG_", "TEXT_VOID", "KLD_VOID")) for x in a["gates"]):
            a["verdict"] = "VOID"
        elif any(x.startswith(("OPS_FAIL", "TEXT_FAIL", "KLD_FAIL")) for x in a["gates"]):
            a["verdict"] = "FAIL"
        elif st.get("badhost"):
            a["verdict"] = "BADHOST"
        elif noisy:
            a["verdict"] = "NOISY"
        elif g is None:
            a["verdict"] = "VOID"; a["gates"].append("no paired timings")
        elif any(e[sc] is not None and e[sc] < -max(1.0, band) for sc in tg) or (e["pp8k"] is not None and e["pp8k"] < -max(2.0, band)):
            a["verdict"] = "REGRESS"
        elif g >= 3.0 + band:
            a["verdict"] = "PROMOTE"
        elif g >= max(1.0, band):
            a["verdict"] = "RIDER"
        else:
            a["verdict"] = "NEUTRAL"
        res["arms"][arm] = a
    return res


def summarize(st):
    out = {"os": st.get("os"), "void": st.get("void") or [], "badhost": st.get("badhost"), "aa": st.get("aa"), "cells": {},
           "items": [], "kv": {c: (v or {}).get("kv") for c, v in (st.get("studio") or {}).items()},
           "argv_source": {c: (v or {}).get("source") for c, v in (st.get("studio") or {}).items()}, "not_run": st.get("not_run") or []}
    if out["void"]:
        out["items"].append("LEG VOID: %s" % "; ".join(out["void"]))
        return out
    for c in st.get("cells") or []:
        rows = (st.get("rows") or {}).get(c)
        if rows is None and c not in (st.get("eng") or {}):
            for item, arm in ITEM.get(c, []):
                out["items"].append("%s %s/%s: NOT_RUN" % (item, c, arm))
            continue
        j = judge_cell(c, st, rows or [])
        out["cells"][c] = j
        for item, arm in ITEM.get(c, []):
            a = j["arms"].get(arm, {"verdict": "NOT_RUN"})
            bits = ["%s %s/%s: %s" % (item, c, arm, a["verdict"])]
            if a.get("g") is not None:
                bits.append("g %+.2f%% (band %.2f%%)" % (a["g"], j["band"] or -1))
            if a.get("eff"):
                bits.append("eff " + " ".join("%s %+.2f" % (k, v) for k, v in a["eff"].items() if v is not None))
            if a.get("kld"):
                bits.append("KLD %s %s S_aa %s, text differs %d/%d" % (arm, a["kld"][arm], a["kld"]["S_aa"],
                                                                         len(a["text"]["differ"]), a["text"]["compared"]))
            if a.get("why"):
                bits.append(a["why"])
            if a.get("gates"):
                bits.append("gates: " + "; ".join(a["gates"][:4]))
            out["items"].append(" | ".join(bits))
    return out


def write(outdir, s):
    json.dump(s, open(os.path.join(outdir, "verdict149.json"), "w", encoding="utf-8"), indent=1)
    L = ["# o1 r149 gfx1151 AMD CI leg (%s)" % s.get("os"), ""]
    L.append("A/A probe: %s; BADHOST %s" % (json.dumps(s.get("aa")), s.get("badhost")))
    L.append("Studio argv source: %s; KV types: %s" % (json.dumps(s.get("argv_source")), json.dumps(s.get("kv"))))
    if s.get("not_run"):
        L.append("NOT_RUN: %s" % "; ".join(s["not_run"]))
    L += ["", "## Verdicts"] + ["- " + x for x in s["items"]]
    for c, j in s["cells"].items():
        L += ["", "## %s (band %s)" % (c, j.get("band"))] + ["- note: " + n for n in j["notes"]]
        L += ["- %s: %s" % (arm, json.dumps(a)) for arm, a in j["arms"].items()]
    open(os.path.join(outdir, "SUMMARY149.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    for x in s["items"]:
        print("VERDICT " + x)


# ------------------------------------------------------------------ self-test
def _mk(cell, arms, rounds=3, effects=None, noise=None, text=None, eng=None, missing_line=None, leak=None):
    effects = effects or {}; noise = noise or {}; text = text or {}
    rows = []
    for rd in range(rounds):
        for arm in arms:
            r = {"arm": arm, "round": rd, "tag": "%s_%s_r%d" % (cell, arm, rd), "eng": {sw: 1 for sw in ARM_SW[arm]}}
            if missing_line == (arm, rd):
                r["eng"] = {}
            if leak == (arm, rd):
                r["eng"][E_FA] = 1
            for sc in ("pp8k", "d0", "d16k", "d64k"):
                base = {"pp8k": 600.0, "d0": 40.0, "d16k": 30.0, "d64k": 20.0}[sc]
                f = 1 + effects.get(arm, {}).get(sc, 0) / 100 + noise.get((arm, rd), 0) / 100
                r[sc] = {"tps": base * f, "md5": "m%s%d" % (sc, rd) + text.get((arm, rd, sc), "")}
            r["ident"] = {"id_a": "a%d" % rd}
            rows.append(r)
    e = eng if eng is not None else {"matrix_arms": arms}
    return rows, e


def selftest():
    cases = []

    def chk(name, st, cell, arm, want):
        s = summarize(st)
        got = (s["cells"].get(cell) or {}).get("arms", {}).get(arm, {}).get("verdict")
        cases.append((name, got == want, got, want))

    def base(cell, rows, eng, **kw):
        st = {"os": "linux", "cells": [cell], "rows": {cell: rows}, "eng": {cell: eng}, "aa": {"spread_pct": 0.4}, "badhost": False,
              "ops": {}, "kld": {"ink": {"NV": {"mean_kld": 2e-4, "same_top_p": 99.1, "engaged": 2}, "S_aa": {"mean_kld": 0.0, "engaged": 0}},
                                    "q38": {"FA": {"mean_kld": 3e-4, "same_top_p": 99.3, "engaged": 1},
                                            "S_aa": {"mean_kld": 0.0, "same_top_p": 99.6, "engaged": 0}}}}
        st.update(kw); return st
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 6, "d64k": 12}})
    chk("16c promote", base("q38", r, e), "q38", "FA", "PROMOTE")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 1.5, "d64k": 2}})
    chk("16c rider", base("q38", r, e), "q38", "FA", "RIDER")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 0.2, "d64k": 0.1}})
    chk("16c neutral", base("q38", r, e), "q38", "FA", "NEUTRAL")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 5, "d64k": -3}})
    chk("16c regress", base("q38", r, e), "q38", "FA", "REGRESS")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 8, "d64k": 8}}, text={("FA", 1, "d64k"): "x"})
    chk("16c text differs, KLD ok -> judged by KLD", base("q38", r, e), "q38", "FA", "PROMOTE")
    q = lambda fa, aa, tp: {"q38": {"FA": {"mean_kld": fa, "same_top_p": tp, "engaged": 1}, "S_aa": {"mean_kld": aa, "same_top_p": 99.6}}}
    chk("16c KLD fail", base("q38", r, e, kld=q(2.5e-3, 1e-4, 99.5)), "q38", "FA", "FAIL")
    chk("16c same-top-p fail", base("q38", r, e, kld=q(5e-4, 1e-4, 98.9)), "q38", "FA", "FAIL")
    chk("16c KLD not engaged", base("q38", r, e, kld={"q38": {"FA": {"mean_kld": 0.0, "engaged": 0}, "S_aa": {"mean_kld": 0.0}}}),
        "q38", "FA", "VOID")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 8, "d64k": 8}}, text={("FA", 1, "d64k"): "x", ("S_aa", 1, "d64k"): "y"})
    r, e = _mk("q4", ["S", "M8", "S_aa"], effects={"M8": {"d0": 8, "d16k": 8}}, text={("M8", 1, "d16k"): "x", ("S_aa", 1, "d16k"): "y"})
    chk("md5 judge: unstable S skips the round", base("q4", r, e), "q4", "M8", "PROMOTE")
    r, e = _mk("q4", ["S", "M8", "S_aa"], effects={"M8": {"d0": 8, "d16k": 8}}, text={("M8", 1, "d16k"): "x"})
    chk("md5 judge: text fail", base("q4", r, e), "q4", "M8", "FAIL")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 8, "d64k": 8}}, missing_line=("FA", 2))
    chk("16c ENG_MISS void", base("q38", r, e), "q38", "FA", "VOID")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 8, "d64k": 8}}, leak=("S", 0))
    chk("S leak voids cell", base("q38", r, e), "q38", "FA", "VOID")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 8, "d64k": 8}, "S_aa": {"d16k": 2.5}})
    chk("noisy band", base("q38", r, e), "q38", "FA", "NOISY")
    r, e = _mk("q38", ["S", "FA", "S_aa"], effects={"FA": {"d16k": 8, "d64k": 8}})
    chk("badhost", base("q38", r, e, badhost=True), "q38", "FA", "BADHOST")
    st = base("q38", r, e, ops={"GGML_HIP_FA_GQA_PAD=1 FLASH_ATTN_EXT x": {"ok_gate": False, "new_fail": ["a"], "ON": {"ok": 3}}})
    chk("ops fail", st, "q38", "FA", "FAIL")
    r, e = _mk("q4", ["S", "M4", "M8", "S_aa"], effects={"M8": {"d0": 5, "d16k": 4}, "M4": {"d0": 2, "d16k": 1.5}})
    e = {"matrix_arms": ["S", "M4", "M8", "S_aa"], "SH": {"lines": {E_SH: 0}}, "M8SH": {"lines": {E_SH: 0, E_MOE: 1}}}
    chk("16a M8 promote", base("q4", r, e), "q4", "M8", "PROMOTE")
    chk("16a M4 rider", base("q4", r, e), "q4", "M4", "RIDER")
    chk("16a SH inert", base("q4", r, e), "q4", "SH", "INERT")
    st = base("q4", r, e, ops={"GGML_HIP_MMVQ_MOE_UNROLL=8 MUL_MAT_ID x": {"ok_gate": False, "new_fail": ["a"], "ON": {"ok": 3}}})
    chk("16a ops fail M8 only: M8 FAIL", st, "q4", "M8", "FAIL")
    chk("16a ops fail M8 only: M4 kept", st, "q4", "M4", "RIDER")
    r, e = _mk("ink", ["S", "NV", "S_aa"], effects={"NV": {"d0": 6, "d16k": 5}}, text={("NV", 0, "d16k"): "z"})
    chk("16b promote, text differs, KLD ok", base("ink", r, e), "ink", "NV", "PROMOTE")
    chk("16b KLD fail", base("ink", r, e, kld={"ink": {"NV": {"mean_kld": 4e-3, "engaged": 1}, "S_aa": {"mean_kld": 0.0}}}), "ink", "NV", "FAIL")
    chk("16b KLD not engaged", base("ink", r, e, kld={"ink": {"NV": {"mean_kld": 0.0, "engaged": 0}, "S_aa": {"mean_kld": 0.0}}}), "ink", "NV", "VOID")
    r, e = _mk("e3", ["S", "E3"], rounds=2)
    for x in r:
        x["eng"] = {}
    chk("148a control ok", base("e3", r, e), "e3", "E3", "CONTROL_OK")
    r2 = json.loads(json.dumps(r)); r2[1]["eng"] = {E_E3: 1}
    chk("148a control engaged", base("e3", r2, e), "e3", "E3", "CONTROL_ENGAGED")
    r3 = json.loads(json.dumps(r)); r3[3]["d0"]["md5"] = "zz"
    chk("148a control text fail", base("e3", r3, e), "e3", "E3", "CONTROL_TEXT_FAIL")
    s = summarize({"os": "linux", "void": ["build hip failed"], "cells": ["q38"]})
    cases.append(("leg void", s["items"][0].startswith("LEG VOID"), s["items"][0], "LEG VOID"))
    s = summarize({"os": "linux", "cells": ["q38", "ink"], "rows": {}, "eng": {}, "not_run": ["q38: model download failed"]})
    cases.append(("not run", any("NOT_RUN" in x for x in s["items"]), s["items"], "NOT_RUN"))
    ok = sum(1 for c in cases if c[1])
    for c in cases:
        print("%s %-40s got %s want %s" % ("PASS" if c[1] else "FAIL", c[0], c[2], c[3]))
    print("selftest %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    rc = 0
    for d in sys.argv[1:]:
        p = os.path.join(d, "r149_status.json")
        if not os.path.exists(p):
            print("VERDICT LEG VOID: no r149_status.json in %s" % d); rc = 1; continue
        s = summarize(json.load(open(p, encoding="utf-8")))
        write(d, s)
    return rc


if __name__ == "__main__":
    sys.exit(main())
