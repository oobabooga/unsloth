#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ254vk.py OUT_DIR [OUT_DIR2 ...] | --selftest : verdicts for the o1 r189 row 254 gfx1151 Vulkan legs (r254vk.py out/r254_status.json).

Arms: S (off), C = a1 r50 GGML_VK_INK_CTRL=1, S_aa. Derived from o1 r157 summ157vk.py (same eff / band / text logic).
  eff(X, sc) = median over rounds of X_r / S_r - 1 (paired by round); band_dec = max |eff(S_aa, d0 | d16k)|, band_pp = |eff(S_aa, pp8k)|
  g(C) = geomean over d0, d16k of (1 + eff) - 1
Gates:
  ENG_LEAK   an INK_CTRL line in an S / S_aa launch, KLD run or an off / aa device-test run (every arm VOID)
  ENG_MISS   a matrix launch of C lacks the line (the eng pass already drops a C that printed nothing: INERT)
  FITON      C's line must print with Studio's argv forced to --fit on
  INK_TEST   paired device test (35 cases): rc 0, T*2304 floats, line only when enabled with T <= 512 and no exposed gate,
             off == off_aa (A/A), off == on byte for byte. Any case failing = FAIL (a1: a stable byte difference blocks promotion)
  KLD        A (-ub 4) and B (-ub 512): C <= S_aa + 1e-4 (within A/A; the fusion is meant to be exact); line absent = KLD_VOID
  TEXT       greedy md5 (d0 d16k ident) == S in every round where S and S_aa agree
Verdicts (C): PROMOTE g >= 3 + band_dec; RIDER (keep, opt-in) g >= max(1, band_dec) or pp8k >= max(1, band_pp), no regression;
  REGRESS d0 / d16k < -max(1, band_dec) or pp8k < -max(2, band_pp); else NEUTRAL (exact, no measurable gain: a1's +1.1-1.3% sits
  inside a 2% band). NOISY: band > 2%. BADHOST: A/A probe d0 spread > 2%.
"""
import json, math, os, statistics as stt, sys

E_IC = "GGML_VK_INK_CTRL"
ARM_ENV = {"S": {}, "S_aa": {}, "C": {E_IC: "1"}}
ITEM = [("row 254 (a1 r50 ink-ctrl)", "C")]
KLD_OF = {"C": ["A", "B"]}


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
        if (c.get("off") or {}).get("eng") or (c.get("aa") or {}).get("eng"):
            out.append("ink_test off/aa"); break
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
        if arm == "C":
            fo = ((st.get("fit_on") or {}).get(arm) or {}).get("lines") or {}
            need = [E_IC]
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
        if arm == "C":
            it = st.get("ink_test") or {}
            if not it:
                a["gates"].append("INK_TEST_VOID (not run)")
            elif not it.get("ok_gate"):
                bad = [k for k, v in (it.get("cases") or {}).items() if not v.get("ok")]
                voidaa = [k for k, v in (it.get("cases") or {}).items() if not v.get("aa_same")]
                if voidaa and len(voidaa) == len(bad):
                    a["gates"].append("INK_TEST_VOID (A/A off != off_aa: %s)" % voidaa[:5])
                else:
                    a["gates"].append("INK_TEST_FAIL %s" % bad[:5])
        a["kld"] = {}
        for name in KLD_OF[arm]:
            k = (st.get("kld") or {}).get(name) or {}
            x, aa = k.get(arm) or {}, k.get("S_aa") or {}
            a["kld"][name] = {"kld": x.get("mean_kld"), "S_aa": aa.get("mean_kld"), "same_top_p": x.get("same_top_p"),
                              "same_top_p_aa": aa.get("same_top_p"), "lines": x.get("engaged")}
            need = sws
            if x.get("mean_kld") is None or aa.get("mean_kld") is None:
                a["gates"].append("KLD_VOID %s (missing)" % name)
            elif not all(((x.get("engaged") or {}).get(sw, 0) > 0) for sw in need):
                a["gates"].append("KLD_VOID %s (line absent in the KLD run: %s)" % (name, x.get("engaged")))
            elif x["mean_kld"] > max(aa["mean_kld"], 0.0) + 1e-4:
                a["gates"].append("KLD_FAIL %s %.6f (S_aa %.6f; must sit within A/A)" % (name, x["mean_kld"], aa["mean_kld"]))
        diff, n, uns = text_check(rows, arm)
        a["text"] = {"compared": n, "differ": diff[:10], "unstable": uns}
        if arm == "C":
            if diff:
                a["gates"].append("TEXT_FAIL %s" % diff[:4])
            if n == 0 and ar:
                a["gates"].append("TEXT_VOID (nothing compared)")
        e = {sc: eff(rows, arm, sc) for sc in ("pp8k", "d0", "d16k")}
        a["eff"] = {k: (round(v, 2) if v is not None else None) for k, v in e.items()}
        tv = [e[sc] for sc in ("d0", "d16k") if e[sc] is not None]
        g = (math.prod(1 + v / 100 for v in tv) ** (1 / len(tv)) - 1) * 100 if tv else None
        a["g"] = round(g, 2) if g is not None else None
        band = band_dec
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
        elif band is None or band > 2.0 or band_pp is None or band_pp > 2.0:
            a["verdict"] = "NOISY"
        elif g is None:
            a["verdict"] = "VOID"; a["gates"].append("no paired timings")
        elif dec_regress or (e["pp8k"] is not None and e["pp8k"] < -max(2.0, band_pp or 0.0)):
            a["verdict"] = "REGRESS"
        elif g >= 3.0 + (band_dec or 0.0):
            a["verdict"] = "PROMOTE"
        elif g >= bd or (e["pp8k"] is not None and e["pp8k"] >= bp):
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
    json.dump(s, open(os.path.join(outdir, "verdict254.json"), "w", encoding="utf-8"), indent=1)
    L = ["# o1 r189 row 254 gfx1151 Vulkan leg (%s): a1 r50 GGML_VK_INK_CTRL" % s.get("os"), ""]
    L.append("A/A probe: %s; BADHOST %s; Studio argv source: %s" % (json.dumps(s.get("aa")), s.get("badhost"), s.get("argv_source")))
    L.append("fit-on probe: %s" % json.dumps(s.get("fit_on")))
    if s.get("not_run"):
        L.append("NOT_RUN: %s" % "; ".join(s["not_run"]))
    L += ["", "## Verdicts"] + ["- " + x for x in s["items"]]
    j = s.get("judge")
    if j:
        L += ["", "## Detail (band dec %s, pp %s)" % (j.get("band_dec"), j.get("band_pp"))] + ["- note: " + n for n in j["notes"]]
        L += ["- %s: %s" % (arm, json.dumps(a)) for arm, a in j["arms"].items()]
    open(os.path.join(outdir, "SUMMARY254.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    for x in s["items"]:
        print("VERDICT " + x)


# ------------------------------------------------------------------ self-test
ARMS = ["S", "C", "S_aa"]


def _mk(effects=None, rounds=3, text=None, missing=None, leak=None):
    effects = effects or {}; text = text or {}; rows = []
    for rd in range(rounds):
        for arm in ARMS:
            r = {"arm": arm, "round": rd, "tag": "%s_r%d" % (arm, rd), "eng": {sw: 1 for sw in ARM_ENV[arm]}}
            if missing == (arm, rd):
                r["eng"] = {}
            if leak == (arm, rd):
                r["eng"][E_IC] = 1
            for sc in ("pp8k", "d0", "d16k"):
                base = {"pp8k": 600.0, "d0": 40.0, "d16k": 30.0}[sc]
                r[sc] = {"tps": base * (1 + effects.get(arm, {}).get(sc, 0) / 100), "md5": "m%s%d" % (sc, rd) + text.get((arm, rd, sc), "")}
            r["ident"] = {"id_a": "a%d" % rd}
            rows.append(r)
    return rows


def _case(ok=True, aa=True):
    return {"ok": ok, "aa_same": aa, "off": {"eng": 0}, "on": {"eng": 1}, "aa": {"eng": 0}}


def _st(rows, **kw):
    st = {"os": "linux", "rows": rows, "eng": {"matrix_arms": ARMS}, "aa": {"spread_pct": 0.3}, "badhost": False,
          "fit_on": {"C": {"lines": {E_IC: 1}}},
          "ink_test": {"ok_gate": True, "cases": {"t3_s0_keep0": _case(), "t512_s3_keep1": _case()}},
          "kld": {"A": {"base_eng": {}, "C": {"mean_kld": 0.0, "engaged": {E_IC: 1}}, "S_aa": {"mean_kld": 0.0, "engaged": {}}},
                  "B": {"base_eng": {}, "C": {"mean_kld": 1e-6, "engaged": {E_IC: 1}}, "S_aa": {"mean_kld": 0.0, "engaged": {}}}}}
    st.update(kw)
    return st


def selftest():
    cases = []

    def chk(name, st, arm, want):
        got = judge(st)["arms"].get(arm, {}).get("verdict")
        cases.append((name, got == want, got, want))
    W = {"C": {"d0": 1.3, "d16k": 1.2, "pp8k": 1.1}}
    r = _mk(W)
    chk("rider at a1's projection", _st(r), "C", "RIDER")
    chk("promote", _st(_mk({"C": {"d0": 5, "d16k": 4}})), "C", "PROMOTE")
    chk("neutral", _st(_mk({"C": {"d0": 0.3, "d16k": 0.2, "pp8k": 0.2}})), "C", "NEUTRAL")
    chk("regress d16k", _st(_mk({"C": {"d0": 2, "d16k": -3}})), "C", "REGRESS")
    chk("text differs -> FAIL", _st(_mk(W, text={("C", 1, "d16k"): "x"})), "C", "FAIL")
    chk("unstable S round skipped", _st(_mk(W, text={("C", 1, "d16k"): "x", ("S_aa", 1, "d16k"): "y"})), "C", "RIDER")
    st = _st(r); st["kld"]["B"]["C"]["mean_kld"] = 3e-4
    chk("KLD outside A/A -> FAIL", st, "C", "FAIL")
    st = _st(r); st["kld"]["A"]["C"]["engaged"] = {}
    chk("KLD line absent -> VOID", st, "C", "VOID")
    st = _st(r); st["fit_on"]["C"]["lines"] = {}
    chk("fit-on miss -> VOID", st, "C", "VOID")
    st = _st(r); st["ink_test"] = {"ok_gate": False, "cases": {"t3_s0_keep0": _case(ok=False)}}
    chk("device test byte diff -> FAIL", st, "C", "FAIL")
    st = _st(r); st["ink_test"] = {"ok_gate": False, "cases": {"t3_s0_keep0": _case(ok=False, aa=False)}}
    chk("device test A/A diff -> VOID", st, "C", "VOID")
    st = _st(r); st["ink_test"] = {}
    chk("device test not run -> VOID", st, "C", "VOID")
    chk("ENG_MISS", _st(_mk(W, missing=("C", 2))), "C", "VOID")
    chk("S leak voids", _st(_mk(W, leak=("S", 0))), "C", "VOID")
    chk("noisy", _st(_mk(dict(W, S_aa={"d0": 2.5}))), "C", "NOISY")
    chk("badhost", _st(r, badhost=True), "C", "BADHOST")
    st = _st(r); st["eng"] = {"matrix_arms": ["S", "S_aa"], "C": {"lines": {E_IC: 0}}}
    chk("C inert (no line in eng pass)", st, "C", "INERT")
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
        p = os.path.join(d, "r254_status.json")
        if not os.path.exists(p):
            print("VERDICT LEG VOID: no r254_status.json in %s" % d); rc = 1; continue
        s = summarize(json.load(open(p, encoding="utf-8")))
        write(d, s)
    return rc


if __name__ == "__main__":
    sys.exit(main())
