#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ157vk.py OUT_DIR [OUT_DIR2 ...] | --selftest : verdicts for the o1 r157 gfx1151 Vulkan legs (r157vk.py out/r157_status.json).

Arms: S (off), V199 = 24a GGML_VK_NVFP4_MMVQ, V201 = 24c GGML_VK_RDNA_MMV_TUNE, B42 = a1 r42 GGML_VK_INK_BIAS, ALL = all three, S_aa.
  eff(X, sc) = median over rounds of X_r / S_r - 1 (paired by round); band_dec = max |eff(S_aa, d0 | d16k)|, band_pp = |eff(S_aa, pp8k)|
  g(X) = geomean over d0, d16k of (1 + eff) - 1
Gates (each voids or fails the arm):
  ENG_LEAK   any engagement line in an S / S_aa launch, op run or KLD run (voids every arm)
  ENG_MISS   a matrix launch of the arm lacks one of its lines (the eng pass already dropped arms that printed nothing: INERT)
  FITON      V199 / ALL: the 24a line (ALL: 24a + 24c) must print in the launch with Studio's argv forced to --fit on
  OPS        test-backend-ops (V199 / V201 / ALL configs): ON failures a subset of S's, > 0 cases, case count == N/M summary,
             the switch's line printed in the op run; B42 / ALL: test-vk-ink-bias off == on bytes, rc 0, line only at 65..512
  KLD        V199 / V201: KLD A (-ub 4) <= 1e-3 and <= S_aa + 1e-3; B42: KLD B (-ub 512) <= S_aa + 1e-4 (within A/A);
             ALL: both. KLD_VOID: missing, or the arm's line absent from its KLD log
  TEXT       B42: greedy md5 (d0 d16k ident) == S in every round where S and S_aa agree (a1 r42: identical text)
Verdicts: V199 / V201 / ALL: PROMOTE g >= 3 + band_dec; RIDER g >= max(1, band_dec); REGRESS d0 / d16k < -max(1, band_dec) or pp8k
  < -max(2, band_pp); else NEUTRAL. B42: PROMOTE pp8k >= max(1, band_pp) with no decode regression; REGRESS pp8k < -max(1, band_pp)
  or decode regression; else NEUTRAL. NOISY: the arm's band > 2%. BADHOST: A/A probe d0 spread > 2%.
"""
import json, math, os, statistics as stt, sys

E_NV, E_RT, E_IB = "GGML_VK_NVFP4_MMVQ", "GGML_VK_RDNA_MMV_TUNE", "GGML_VK_INK_BIAS"
ARM_ENV = {"S": {}, "S_aa": {}, "V199": {E_NV: "1"}, "V201": {E_RT: "1"}, "B42": {E_IB: "1"}, "ALL": {E_NV: "1", E_RT: "1", E_IB: "1"}}
ITEM = [("row 199 (24a)", "V199"), ("row 201 (24c)", "V201"), ("rider a1 r42", "B42"), ("compose 24a+24c+42", "ALL")]
KLD_OF = {"V199": ["A"], "V201": ["A"], "B42": ["B"], "ALL": ["A", "B"]}


def tps(row, sc):
    return (row.get(sc) or {}).get("tps")


def eff(rows, arm, sc):
    by = {}
    for r in rows:
        if not r.get("error"):
            by.setdefault(r["round"], {})[r["arm"]] = r
    rat = [tps(d[arm], sc) / tps(d["S"], sc) - 1 for d in by.values() if arm in d and "S" in d and tps(d[arm], sc) and tps(d["S"], sc)]
    return stt.median(rat) * 100 if rat else None


def md5s(row):
    out = {sc: (row.get(sc) or {}).get("md5") for sc in ("d0", "d16k")}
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


def leaks(st):
    out = []
    for r in st.get("rows") or []:
        if r["arm"] in ("S", "S_aa") and any(v > 0 for v in (r.get("eng") or {}).values()):
            out.append(r["tag"])
    if any(v > 0 for v in ((st.get("eng") or {}).get("S", {}).get("lines") or {}).values()):
        out.append("eng:S")
    for k, o in (st.get("ops") or {}).items():
        if o.get("leak"):
            out.append("ops S: " + k.split(" ")[1])
    for name, k in (st.get("kld") or {}).items():
        if any(v > 0 for v in (k.get("base_eng") or {}).values()):
            out.append("kld %s base" % name)
        if any(v > 0 for v in ((k.get("S_aa") or {}).get("engaged") or {}).values()):
            out.append("kld %s S_aa" % name)
    for c in ((st.get("ink_test") or {}).get("cases") or {}).values():
        if c.get("S", {}).get("eng"):
            out.append("ink_test S"); break
    return out


def judge(st):
    rows = st.get("rows") or []
    eng = st.get("eng") or {}
    keep = eng.get("matrix_arms") or sorted({r["arm"] for r in rows})
    ed = [abs(e) for e in (eff(rows, "S_aa", sc) for sc in ("d0", "d16k")) if e is not None]
    band_dec = max(ed) if ed else None
    ep = eff(rows, "S_aa", "pp8k")
    band_pp = abs(ep) if ep is not None else None
    res = {"band_dec": band_dec, "band_pp": band_pp, "arms": {}, "notes": []}
    lk = leaks(st)
    if lk:
        res["notes"].append("ENG_LEAK: %s (every arm VOID)" % lk[:6])
    for _, arm in ITEM:
        sws = list(ARM_ENV[arm]); a = {"gates": []}
        if arm not in keep:
            lines = (eng.get(arm) or {}).get("lines")
            a["verdict"] = "NOT_RUN" if lines is None else "INERT"
            if lines is not None:
                a["why"] = "eng pass lines %s (UNEXPECTED on gfx1151: check the device gate)" % lines
            res["arms"][arm] = a; continue
        ar = [r for r in rows if r["arm"] == arm]
        for r in ar:
            ln = r.get("eng") or {}
            if not r.get("error") and any(ln.get(sw, 0) == 0 for sw in sws):
                a["gates"].append("ENG_MISS %s" % r["tag"])
            if any(v > 0 for sw, v in ln.items() if sw not in sws):
                a["gates"].append("ENG_LEAK %s" % r["tag"])
        if arm in ("V199", "ALL"):
            fo = ((st.get("fit_on") or {}).get(arm) or {}).get("lines") or {}
            need = [E_NV] if arm == "V199" else [E_NV, E_RT]
            if not all(fo.get(sw, 0) > 0 for sw in need):
                a["gates"].append("FITON_MISS (lines %s under --fit on)" % fo)
        for key, o in (st.get("ops") or {}).items():
            cfg = key.split(" ")[0]
            if cfg == arm or (arm == "ALL" and cfg == "ALL"):
                if not o.get("ok_gate"):
                    a["gates"].append("OPS_FAIL %s (new fails %d, ON ok %s, summary %s)" % (key[:60], len(o.get("new_fail") or []),
                                                                                          (o.get("ON") or {}).get("ok"), (o.get("ON") or {}).get("summary")))
                if not o.get("eng_ok"):
                    a["gates"].append("OPS_ENG_MISS %s" % key[:60])
        if arm in ("V199", "V201") and not any(k.split(" ")[0] == arm for k in (st.get("ops") or {})):
            a["gates"].append("OPS_VOID (no op run)")
        if arm in ("B42", "ALL"):
            it = st.get("ink_test") or {}
            if not it:
                a["gates"].append("INK_TEST_VOID (not run)")
            elif not it.get("ok_gate"):
                bad = [k for k, v in (it.get("cases") or {}).items() if not v.get("ok")]
                a["gates"].append("INK_TEST_FAIL %s" % bad[:5])
        a["kld"] = {}
        for name in KLD_OF[arm]:
            k = (st.get("kld") or {}).get(name) or {}
            x, aa = k.get(arm) or {}, k.get("S_aa") or {}
            a["kld"][name] = {"kld": x.get("mean_kld"), "S_aa": aa.get("mean_kld"), "same_top_p": x.get("same_top_p"),
                              "same_top_p_aa": aa.get("same_top_p"), "lines": x.get("engaged")}
            need = [E_NV, E_RT] if (name == "A" and arm == "ALL") else [E_IB] if name == "B" else sws
            if x.get("mean_kld") is None or aa.get("mean_kld") is None:
                a["gates"].append("KLD_VOID %s (missing)" % name)
            elif not all(((x.get("engaged") or {}).get(sw, 0) > 0) for sw in need):
                a["gates"].append("KLD_VOID %s (line absent in the KLD run: %s)" % (name, x.get("engaged")))
            elif name == "A" and (x["mean_kld"] > 1e-3 or x["mean_kld"] > max(aa["mean_kld"], 0.0) + 1e-3):
                a["gates"].append("KLD_FAIL A %.6f (S_aa %.6f)" % (x["mean_kld"], aa["mean_kld"]))
            elif name == "B" and x["mean_kld"] > max(aa["mean_kld"], 0.0) + 1e-4:
                a["gates"].append("KLD_FAIL B %.6f (S_aa %.6f; 42 must sit within A/A)" % (x["mean_kld"], aa["mean_kld"]))
        diff, n, uns = text_check(rows, arm)
        a["text"] = {"compared": n, "differ": diff[:10], "unstable": uns}
        if arm == "B42":
            if diff:
                a["gates"].append("TEXT_FAIL %s" % diff[:4])
            if n == 0 and ar:
                a["gates"].append("TEXT_VOID (nothing compared)")
        e = {sc: eff(rows, arm, sc) for sc in ("pp8k", "d0", "d16k")}
        a["eff"] = {k: (round(v, 2) if v is not None else None) for k, v in e.items()}
        tv = [e[sc] for sc in ("d0", "d16k") if e[sc] is not None]
        g = (math.prod(1 + v / 100 for v in tv) ** (1 / len(tv)) - 1) * 100 if tv else None
        a["g"] = round(g, 2) if g is not None else None
        band = band_pp if arm == "B42" else band_dec
        bd = max(1.0, band_dec or 0.0); bp = max(1.0, band_pp or 0.0)
        dec_regress = any(e[sc] is not None and e[sc] < -bd for sc in ("d0", "d16k"))
        if not ar:
            a["verdict"] = "NOT_RUN"
        elif lk or any(x.startswith(("ENG_", "KLD_VOID", "TEXT_VOID", "OPS_ENG_MISS", "OPS_VOID", "INK_TEST_VOID", "FITON")) for x in a["gates"]):
            a["verdict"] = "VOID"
        elif any(x.startswith(("OPS_FAIL", "KLD_FAIL", "TEXT_FAIL", "INK_TEST_FAIL")) for x in a["gates"]):
            a["verdict"] = "FAIL"
        elif st.get("badhost"):
            a["verdict"] = "BADHOST"
        elif band is None or band > 2.0 or (arm == "ALL" and (band_pp is None or band_pp > 2.0)):
            a["verdict"] = "NOISY"
        elif arm == "B42":
            if e["pp8k"] is None:
                a["verdict"] = "VOID"; a["gates"].append("no paired pp8k")
            elif e["pp8k"] < -bp or dec_regress:
                a["verdict"] = "REGRESS"
            elif e["pp8k"] >= bp:
                a["verdict"] = "PROMOTE"
            else:
                a["verdict"] = "NEUTRAL"
        elif g is None:
            a["verdict"] = "VOID"; a["gates"].append("no paired timings")
        elif dec_regress or (e["pp8k"] is not None and e["pp8k"] < -max(2.0, band_pp or 0.0)):
            a["verdict"] = "REGRESS"
        elif g >= 3.0 + (band_dec or 0.0):
            a["verdict"] = "PROMOTE"
        elif g >= bd:
            a["verdict"] = "RIDER"
        else:
            a["verdict"] = "NEUTRAL"
        res["arms"][arm] = a
    return res


def summarize(st):
    out = {"os": st.get("os"), "void": st.get("void") or [], "badhost": st.get("badhost"), "aa": st.get("aa"), "items": [],
           "argv_source": (st.get("studio") or {}).get("source"), "not_run": st.get("not_run") or [], "fit_on": st.get("fit_on")}
    if out["void"]:
        out["items"].append("LEG VOID: %s" % "; ".join(out["void"]))
        return out
    j = judge(st)
    out["judge"] = j
    for item, arm in ITEM:
        a = j["arms"].get(arm, {"verdict": "NOT_RUN"})
        bits = ["%s %s: %s" % (item, arm, a["verdict"])]
        if a.get("g") is not None:
            bits.append("g %+.2f%% (band dec %.2f%%, pp %.2f%%)" % (a["g"], j["band_dec"] if j["band_dec"] is not None else -1,
                                                                   j["band_pp"] if j["band_pp"] is not None else -1))
        if a.get("eff"):
            bits.append("eff " + " ".join("%s %+.2f" % (k, v) for k, v in a["eff"].items() if v is not None))
        for name, k in (a.get("kld") or {}).items():
            bits.append("KLD %s %s (S_aa %s)" % (name, k.get("kld"), k.get("S_aa")))
        if a.get("text"):
            bits.append("text differs %d/%d" % (len(a["text"]["differ"]), a["text"]["compared"]))
        if a.get("why"):
            bits.append(a["why"])
        if a.get("gates"):
            bits.append("gates: " + "; ".join(a["gates"][:4]))
        out["items"].append(" | ".join(bits))
    return out


def write(outdir, s):
    json.dump(s, open(os.path.join(outdir, "verdict157.json"), "w", encoding="utf-8"), indent=1)
    L = ["# o1 r157 gfx1151 Vulkan leg (%s): rows 199 (24a) + 201 (24c) + rider a1 r42" % s.get("os"), ""]
    L.append("A/A probe: %s; BADHOST %s; Studio argv source: %s" % (json.dumps(s.get("aa")), s.get("badhost"), s.get("argv_source")))
    L.append("fit-on probe: %s" % json.dumps(s.get("fit_on")))
    if s.get("not_run"):
        L.append("NOT_RUN: %s" % "; ".join(s["not_run"]))
    L += ["", "## Verdicts"] + ["- " + x for x in s["items"]]
    j = s.get("judge")
    if j:
        L += ["", "## Detail (band dec %s, pp %s)" % (j.get("band_dec"), j.get("band_pp"))] + ["- note: " + n for n in j["notes"]]
        L += ["- %s: %s" % (arm, json.dumps(a)) for arm, a in j["arms"].items()]
    open(os.path.join(outdir, "SUMMARY157.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    for x in s["items"]:
        print("VERDICT " + x)


# ------------------------------------------------------------------ self-test
ARMS = ["S", "V199", "V201", "B42", "ALL", "S_aa"]


def _mk(effects=None, rounds=3, text=None, missing=None, leak=None):
    effects = effects or {}; text = text or {}; rows = []
    for rd in range(rounds):
        for arm in ARMS:
            r = {"arm": arm, "round": rd, "tag": "%s_r%d" % (arm, rd), "eng": {sw: 1 for sw in ARM_ENV[arm]}}
            if missing == (arm, rd):
                r["eng"] = {}
            if leak == (arm, rd):
                r["eng"][E_NV] = 1
            for sc in ("pp8k", "d0", "d16k"):
                base = {"pp8k": 600.0, "d0": 40.0, "d16k": 30.0}[sc]
                r[sc] = {"tps": base * (1 + effects.get(arm, {}).get(sc, 0) / 100), "md5": "m%s%d" % (sc, rd) + text.get((arm, rd, sc), "")}
            r["ident"] = {"id_a": "a%d" % rd}
            rows.append(r)
    return rows


def _st(rows, **kw):
    ok_op = lambda: {"ok_gate": True, "eng_ok": True, "leak": False, "new_fail": [], "ON": {"ok": 30, "summary": [30, 30]}}
    st = {"os": "linux", "rows": rows, "eng": {"matrix_arms": ARMS}, "aa": {"spread_pct": 0.3}, "badhost": False,
          "fit_on": {"V199": {"lines": {E_NV: 1}}, "ALL": {"lines": {E_NV: 1, E_RT: 1}}},
          "ops": {"V199 MUL_MAT x": ok_op(), "V199 MUL_MAT_ID x": ok_op(), "V201 MUL_MAT x": ok_op(), "ALL MUL_MAT x": ok_op()},
          "ink_test": {"ok_gate": True, "cases": {"T65": {"ok": True, "S": {"eng": 0}}}},
          "kld": {"A": {"base_eng": {}, "V199": {"mean_kld": 2e-4, "engaged": {E_NV: 1}}, "V201": {"mean_kld": 1e-5, "engaged": {E_RT: 1}},
                        "ALL": {"mean_kld": 2.2e-4, "engaged": {E_NV: 1, E_RT: 1}}, "S_aa": {"mean_kld": 0.0, "engaged": {}}},
                  "B": {"base_eng": {}, "B42": {"mean_kld": 0.0, "engaged": {E_IB: 1}}, "ALL": {"mean_kld": 1e-5, "engaged": {E_IB: 1}},
                        "S_aa": {"mean_kld": 0.0, "engaged": {}}}}}
    st.update(kw)
    return st


def selftest():
    cases = []

    def chk(name, st, arm, want):
        got = (summarize(st).get("judge") or {}).get("arms", {}).get(arm, {}).get("verdict")
        cases.append((name, got == want, got, want))
    W = {"V199": {"d0": 10, "d16k": 9}, "V201": {"d0": 1.5, "d16k": 1.2}, "B42": {"pp8k": 1.6}, "ALL": {"d0": 11, "d16k": 10, "pp8k": 1.5}}
    r = _mk(W)
    chk("199 promote", _st(r), "V199", "PROMOTE")
    chk("201 rider", _st(r), "V201", "RIDER")
    chk("42 promote on pp8k", _st(r), "B42", "PROMOTE")
    chk("all promote", _st(r), "ALL", "PROMOTE")
    chk("199 neutral", _st(_mk({"V199": {"d0": 0.3, "d16k": 0.2}})), "V199", "NEUTRAL")
    chk("199 regress", _st(_mk({"V199": {"d0": 5, "d16k": -3}})), "V199", "REGRESS")
    chk("42 neutral", _st(_mk({"B42": {"pp8k": 0.4}})), "B42", "NEUTRAL")
    chk("42 regress decode", _st(_mk({"B42": {"pp8k": 2, "d0": -2}})), "B42", "REGRESS")
    st = _st(r); st["kld"]["A"]["V199"]["mean_kld"] = 2.0e-3
    chk("199 KLD fail (16b level 0.0020)", st, "V199", "FAIL")
    st = _st(r); st["kld"]["A"]["V199"]["engaged"] = {}
    chk("199 KLD line absent -> VOID (r149 cause)", st, "V199", "VOID")
    st = _st(r); st["kld"]["A"]["ALL"]["engaged"] = {E_NV: 1}
    chk("ALL KLD A needs 24c line too", st, "ALL", "VOID")
    st = _st(r); st["kld"]["B"]["B42"]["mean_kld"] = 3e-4
    chk("42 KLD B outside A/A", st, "B42", "FAIL")
    st = _st(r); st["fit_on"]["V199"]["lines"] = {}
    chk("199 fit-on miss", st, "V199", "VOID")
    chk("201 unaffected by fit-on miss", st, "V201", "RIDER")
    st = _st(r); st["ops"]["V199 MUL_MAT x"]["ok_gate"] = False
    chk("199 ops fail", st, "V199", "FAIL")
    chk("201 kept on 199 ops fail", st, "V201", "RIDER")
    st = _st(r); st["ops"]["V201 MUL_MAT x"]["eng_ok"] = False
    chk("201 ops line missing", st, "V201", "VOID")
    st = _st(r); st["ink_test"]["ok_gate"] = False; st["ink_test"]["cases"]["T65"]["ok"] = False
    chk("42 ink test fail", st, "B42", "FAIL")
    chk("ALL ink test fail", st, "ALL", "FAIL")
    chk("42 text fail", _st(_mk(W, text={("B42", 1, "d16k"): "x"})), "B42", "FAIL")
    chk("42 unstable S skips round", _st(_mk(W, text={("B42", 1, "d16k"): "x", ("S_aa", 1, "d16k"): "y"})), "B42", "PROMOTE")
    chk("199 text differs: KLD judges", _st(_mk(W, text={("V199", 1, "d16k"): "x"})), "V199", "PROMOTE")
    chk("ENG_MISS", _st(_mk(W, missing=("V199", 2))), "V199", "VOID")
    chk("S leak voids", _st(_mk(W, leak=("S", 0))), "V201", "VOID")
    chk("noisy", _st(_mk(dict(W, S_aa={"d0": 2.5}))), "V199", "NOISY")
    chk("badhost", _st(r, badhost=True), "V199", "BADHOST")
    st = _st(r); st["eng"] = {"matrix_arms": ["S", "V199", "B42", "ALL", "S_aa"], "V201": {"lines": {E_RT: 0}}}
    chk("201 inert (no line in eng pass)", st, "V201", "INERT")
    s = summarize({"os": "linux", "void": ["build vk failed"]})
    cases.append(("leg void", s["items"][0].startswith("LEG VOID"), s["items"][0], "LEG VOID"))
    ok = sum(1 for c in cases if c[1])
    for c in cases:
        print("%s %-42s got %s want %s" % ("PASS" if c[1] else "FAIL", c[0], c[2], c[3]))
    print("selftest %d/%d" % (ok, len(cases)))
    return 0 if ok == len(cases) else 1


def main():
    if sys.argv[1:] == ["--selftest"]:
        return selftest()
    rc = 0
    for d in sys.argv[1:]:
        p = os.path.join(d, "r157_status.json")
        if not os.path.exists(p):
            print("VERDICT LEG VOID: no r157_status.json in %s" % d); rc = 1; continue
        s = summarize(json.load(open(p, encoding="utf-8")))
        write(d, s)
    return rc


if __name__ == "__main__":
    sys.exit(main())
