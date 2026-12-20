#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ209.py OUT_DIR: r209_status.json -> SUMMARY209.md + verdict209.json (row 209, 26d UNSLOTH_LINUX_ROCM_APU_SPILL).

Shared lane (correctness, no timing claims):
  VOID           no gfx1151 / no status / fake_apu on a real run / a control failed (Fo != M: the fix leaks with the switch
                 unset; Ms != M: main reacts to the switch) / F's plan not engaged on any F launch (no per-launch WARN
                 "Linux ROCm APU carve-out spill:" while F plans --load-mode none past the share) / the server's load_mode line
                 missing or contradicting the argv (M must load mmap, F none) / an arm with no ok launch / busy host
  NOT_REPRODUCED main's plan already pins (--load-mode none) on this runner, or M and F plan the same argv
  REPRODUCED     main plans mmap (no --load-mode none) on the runner's real probes, F plans none and every F launch loads with
                 load_mode = none, completes greedy d0 + chat, no fault, MemAvailable never under the starve floor
  UNSAFE         an F launch starved host RAM (killed under R209_STARVE_MIB) or faulted while M did not: 26d pins past what
                 the host can hold (a REGRESS for the switch, whatever the speed)
  Text: md5 per (scenario, turn) M vs F vs M_aa. M == M_aa != F with the same -c / -ub = TEXT_MISMATCH (load mode must not
  change math); M != M_aa = NONDET (no md5 gate; KLD needed). Different -c / -ub between M and F = KLD_NEEDED (not run here).
Timing lane: same gates, plus decode / prefill medians per scenario from ABBA x3. Band = max over scenarios of the A/A spread
  (|A1 - A2| / mean within a round, both arms). PROMOTE if F >= M x (1 + max(3%, band)) on d0 or chat decode and no scenario
  below M x (1 - max(1%, band)); REGRESS if any scenario below that floor; else NEUTRAL (the plan change is load-only).
  BADHOST if band > 5%."""
import json, os, statistics, sys


def med(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return statistics.median(v) if v else None


def summarize(out):
    sf = os.path.join(out, "r209_status.json")
    if not os.path.exists(sf):
        return {"verdict": "VOID", "why": ["no r209_status.json"]}, "VOID: no status"
    st = json.load(open(sf, encoding="utf-8"))
    hw, caps, L = st.get("hw") or {}, st.get("caps") or {}, st.get("launches") or []
    why, notes = list(st.get("void") or []), []
    if not st.get("dry") and not hw.get("rocminfo_gfx1151"):
        why.append("no gfx1151 in rocminfo")
    if st.get("fake_apu") and not st.get("dry"):
        why.append("fake_apu on a real run")
    ctl = st.get("controls") or {}
    if ctl and not ctl.get("Fo_eq_M"):
        why.append("control Fo != M (fix tree changes the plan with the switch unset)")
    if ctl and not ctl.get("Ms_eq_M"):
        why.append("control Ms != M (main reacts to the switch)")
    if ctl.get("env_M_vs_F"):
        notes.append("child env differs M vs F: %s" % ctl["env_M_vs_F"])
    by = {}
    for r in L:
        by.setdefault(r["arm"], []).append(r)
    okl = {a: [r for r in rs if r.get("status") == "ok"] for a, rs in by.items()}
    for a in (("M", "F") if st.get("mode") == "timing" else ("M", "F", "M_aa")):
        if not okl.get(a):
            why.append("arm %s: no ok launch (%s)" % (a, [r.get("status") for r in by.get(a, [])]))
    if any(r.get("status") == "busy_host" for r in L):
        why.append("busy host before a launch (MemAvailable / GTT gate)")
    m_plan = {r.get("plan_load_mode") for r in by.get("M", []) + by.get("M_aa", [])}
    f_plan = {r.get("plan_load_mode") for r in by.get("F", [])}
    unsafe = [r for r in by.get("F", []) if r.get("starved") or (r.get("fault") and not any(x.get("fault") for x in by.get("M", [])))]
    verdict = None
    if unsafe:
        verdict = "UNSAFE"
    elif m_plan == {"none"}:
        verdict = "NOT_REPRODUCED"; notes.append("main already plans --load-mode none on this runner")
    elif f_plan == m_plan:
        verdict = "NOT_REPRODUCED"; notes.append("F plans the same load mode as main (%s)" % sorted(map(str, m_plan)))
    if verdict is None and not why:
        for r in by.get("F", []):
            if r.get("status") == "ok" and not r.get("plan_engaged"):
                why.append("F r%s: no per-launch engagement WARN in Studio's log" % r.get("round"))
            if r.get("status") == "ok" and r.get("srv_load_mode") != "none":
                why.append("F r%s: server loaded with load_mode=%s, plan said %s" % (r.get("round"), r.get("srv_load_mode"), r.get("plan_load_mode")))
        for r in by.get("M", []) + by.get("M_aa", []):
            if r.get("status") == "ok" and r.get("srv_load_mode") == "none":
                why.append("%s r%s: server loaded none although main planned %s" % (r["arm"], r.get("round"), r.get("plan_load_mode")))
            if r.get("plan_engaged"):
                why.append("%s r%s: engagement WARN in main's log" % (r["arm"], r.get("round")))
        if not why:
            verdict = "REPRODUCED"
    if why and verdict != "UNSAFE":
        verdict = "VOID"
    # text gate
    def md5s(a):
        d = {}
        for r in okl.get(a, []):
            for x in r.get("rows") or []:
                if "md5" in x:
                    d.setdefault((r.get("round"), x["scen"], x.get("turn")), set()).add(x["md5"])  # same prompt only within a round
        return d
    M, F, A = md5s("M"), md5s("F"), md5s("M_aa")
    dflag = ctl.get("M_vs_F") or {}
    same_shape = not any(k in dflag for k in ("-c", "--ctx-size", "-ub", "--ubatch-size", "-b", "--batch-size", "--parallel"))
    text = "NOT_RUN"
    if M and F:
        keys = sorted(set(M) & set(F), key=str)
        nondet = [k for k in keys if len(M[k] | A.get(k, set())) > 1]
        diff = [k for k in keys if M[k] != F[k] and k not in nondet]
        if not same_shape:
            text = "KLD_NEEDED (M vs F differ in %s)" % sorted(k for k in dflag if k in ("-c", "-ub", "--ubatch-size", "--parallel"))
        elif nondet:
            text = "NONDET %s" % nondet
        else:
            text = "IDENTICAL" if not diff else "TEXT_MISMATCH %s" % diff
    res = {"verdict": verdict, "why": why, "notes": notes, "text": text, "regime": hw.get("regime"), "mode": st.get("mode"),
           "runner": {k: hw.get(k) for k in ("carve_out_mib", "ttm_limit_mib", "kfd_vram_mib", "torch", "meminfo_mib", "uname")},
           "plans": {k: {"load_mode": c.get("load_mode"), "unpriced": c.get("unpriced"), "engaged": len(c.get("engaged_lines") or [])}
                     for k, c in caps.items()},
           "M_vs_F": dflag, "O_vs_F": ctl.get("O_vs_F"), "Mnt_vs_M": ctl.get("Mnt_vs_M")}
    res["launches"] = [{k: r.get(k) for k in ("arm", "round", "status", "plan_load_mode", "srv_load_mode", "plan_engaged", "load_s",
                                              "model_buffers", "mem", "fault")} for r in L]
    if hw.get("regime") == "prefer_gtt":
        notes.append("runner regime prefer_gtt: HIP sees the TTM pool, so 26d's carve-out credit (hunk 1) and fit-on ubatch ladder "
                     "(hunk 4) cannot engage here; only the past-share pin (hunks 2/3) is under test")
    # timing
    if st.get("mode") == "timing":
        tm = {}
        for a in ("M", "F"):
            for r in okl.get(a, []):
                for x in r.get("rows") or []:
                    key = "%s.%s" % (x["scen"], x.get("turn"))
                    v = x.get("srv_pp") if x["scen"].startswith("pp") else (x.get("srv_dec") or x.get("dec"))
                    tm.setdefault(a, {}).setdefault(key, {}).setdefault(r["round"], []).append(v)
        band, table = 0.0, {}
        for a in tm:
            for key, rr in tm[a].items():
                for rd, vs in rr.items():
                    vs = [v for v in vs if isinstance(v, (int, float))]
                    if len(vs) == 2 and sum(vs) > 0:
                        band = max(band, abs(vs[0] - vs[1]) / (sum(vs) / 2))
        for key in sorted(set(tm.get("M", {})) & set(tm.get("F", {}))):
            mv = med([v for vs in tm["M"][key].values() for v in vs]); fv = med([v for vs in tm["F"][key].values() for v in vs])
            table[key] = {"M": mv, "F": fv, "ratio": round(fv / mv, 4) if mv and fv else None}
        up, dn = 1 + max(0.03, band), 1 - max(0.01, band)
        tv = "NEUTRAL"
        if band > 0.05:
            tv = "BADHOST"
        elif any(t["ratio"] is not None and t["ratio"] < dn for t in table.values()):
            tv = "REGRESS"
        elif any(t["ratio"] is not None and t["ratio"] >= up for k, t in table.items() if k.startswith(("d0", "chat"))):
            tv = "PROMOTE"
        res["timing"] = {"band": round(band, 4), "promote_at": round(up, 4), "regress_below": round(dn, 4), "table": table, "verdict": tv}
    md = ["# Row 209 (26d UNSLOTH_LINUX_ROCM_APU_SPILL) on AMD CI gfx1151, mode %s" % st.get("mode"), "",
          "**VERDICT: %s**  text: %s%s" % (verdict, text, ("  timing: %s" % res["timing"]["verdict"]) if "timing" in res else ""), "",
          "- runner: regime %s, carve-out %s MiB, TTM %s MiB, KFD VRAM %s MiB, torch %s, MemTotal %s MiB" % (
              hw.get("regime"), hw.get("carve_out_mib"), hw.get("ttm_limit_mib"), hw.get("kfd_vram_mib"),
              json.dumps(hw.get("torch")), (hw.get("meminfo_mib") or {}).get("MemTotal")),
          "- plan diff M vs F: %s" % json.dumps(dflag), "- plan diff O (g15 original) vs F: %s" % json.dumps(ctl.get("O_vs_F")),
          "- chat-only (M_nt) vs M: %s" % json.dumps(ctl.get("Mnt_vs_M"))]
    for w in why:
        md.append("- VOID reason: %s" % w)
    for n in notes:
        md.append("- note: %s" % n)
    md += ["", "| arm | round | status | plan | server | engaged | load s | min MemAvail | max GTT used | max RSS | buffers |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["launches"]:
        m = r.get("mem") or {}
        md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["arm"], r["round"], r["status"], r["plan_load_mode"], r["srv_load_mode"], r["plan_engaged"], r.get("load_s"),
            m.get("min_mem_avail"), m.get("max_gtt_used"), m.get("max_vmrss"), json.dumps(r.get("model_buffers"))))
    if "timing" in res:
        md += ["", "band %.2f%%, PROMOTE at x%.3f, REGRESS below x%.3f" % (100 * res["timing"]["band"], res["timing"]["promote_at"],
                                                                         res["timing"]["regress_below"]),
               "", "| scenario | M | F | F/M |", "|---|---|---|---|"]
        for k, t in res["timing"]["table"].items():
            md.append("| %s | %s | %s | %s |" % (k, t["M"], t["F"], t["ratio"]))
    return res, "\n".join(md) + "\n"


def main():
    out = sys.argv[1]
    res, md = summarize(out)
    json.dump(res, open(os.path.join(out, "verdict209.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(out, "SUMMARY209.md"), "w", encoding="utf-8").write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
