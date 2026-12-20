#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ157.py OUT_DIR: SUMMARY157.md + verdict157.json from out/r157_status.json (o1 r157, row 182 correction; see r157ci.py).

Verdict fields (thresholds in cmp157.arm_class; every arm is scored against the same KLD base = C at ub 1024, same binary):
  repro     REPRO        U8 or U8_r2 is NAN / BAD while C8 is finite and C8_aa reproduces C8 (A/A)
            NO_REPRO     U8 and U8_r2 both OK / DRIFT (the r182 NaN did not come back: report, nothing else is judged)
            VOID         no base, C8 not finite, or C8_aa != C8 PPL (nondeterministic reference)
  determinism  U8 class == U8_r2 class
  fix156a   FIX          K1 OK, engaged (UMA line + 'cudaMemcpyDefault for all explicit kinds' line + routed > 0); off path from C_K1
                         when run, else r156 run 50594423285 (C_K1 == C on the server)
            FIX_OFFPATH_UNPROVEN  K1 as FIX but a C_K1 arm ran and is not OK / has no 'ignored' line
            NOT_FIXED    K1 NAN / BAD;  PARTIAL  K1 DRIFT;  NOT_ENGAGED  K1 OK but no engagement line (cannot credit 156a)
            attribution K2 (D2D only) / K3 (H<->D only): FIXES (OK) / BROKEN (NAN/BAD) / DRIFT
  regime    per U ubatch: NAN / BAD / FINE (FINE = not NAN, PPL ratio vs C8 <= 1.02, KLD within the BAD bound); U2 vs C2 when C2 ran
  probes    each U probe arm vs C8 (P_NOFA vs C_NOFA): FIXES (OK) / BROKEN / DRIFT. Managed-memory advice arms (P_NOCOARSE,
            P_PREFLOC, P_PREFETCH) count only with their 'o1 probe: GGML_O1_UMA_*=1' line, else NOT_ENGAGED
  tdump     diverge (U vs C none-mode, A/A identical required, else NONDET and advisory), first diff call, first NaN call, and per
            examined call the cmp182 class (OP / SRC_STATE / SRC_STALE / SHAPE) + the NaN origin (NAN_OP / NAN_STALE / NAN_FROM_STATE)
            -> first_wrong_op = the deepest examined call's OP node or NAN_OP node; SYNC_SENSITIVE when the all-nodes run (which
            syncs after every node) shows U == C at that call while none-mode diverged
"""
import json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmp157 import arm_class  # noqa: E402


def f(x):
    try:
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else v
    except (TypeError, ValueError):
        return None


def fine(a, ref):
    c = arm_class(a, ref)
    if c in ("NAN", "BAD", "ERROR", "FAULT", "NOT_RUN", "NOREF"):
        return c
    return "FINE"


def main(out):
    st = json.load(open(os.path.join(out, "r157_status.json"), encoding="utf-8"))
    P = st.get("ppl", {})
    c8, aa = P.get("C8"), P.get("C8_aa")
    V = {"void": list(st.get("void", [])), "not_run": list(st.get("not_run", []))}
    cls = {n: arm_class(a, c8, aa) for n, a in P.items() if n != "BASE"}
    V["classes"] = cls
    # repro
    if not P.get("BASE") or P["BASE"].get("rc") or not c8 or f(c8.get("ppl")) is None:
        V["repro"] = "VOID"; V["void"].append("no base or C8 not finite")
    elif aa and f(aa.get("ppl")) is not None and abs(f(aa["ppl"]) - f(c8["ppl"])) > 1e-6 * f(c8["ppl"]) + 1e-9:
        V["repro"] = "VOID"; V["void"].append("C8_aa PPL %s != C8 PPL %s (nondeterministic reference)" % (aa["ppl"], c8["ppl"]))
    elif any(cls.get(n) in ("NAN", "BAD") for n in ("U8", "U8_r2")):
        V["repro"] = "REPRO"
    elif any(cls.get(n) for n in ("U8", "U8_r2")):
        V["repro"] = "NO_REPRO"
    else:
        V["repro"] = "VOID"
    V["determinism"] = None if not (cls.get("U8") and cls.get("U8_r2")) else ("SAME" if cls["U8"] == cls["U8_r2"] else "DIFFERS")
    # engagement
    eng = {n: {"uma_line": a.get("uma_line"), "eng": a.get("eng"), "routed": a.get("routed"), "ignored": a.get("ignored"),
               "nocoarse_line": a.get("nocoarse_line"), "batch_line": a.get("batch_line")} for n, a in P.items()}
    V["engagement"] = eng
    miss = [n for n, a in P.items() if (a.get("env") or {}).get("GGML_CUDA_ENABLE_UNIFIED_MEMORY") and not a.get("uma_line")]
    if miss:
        V["void"].append("UMA arms without the managed-memory line: %s" % ",".join(miss))
    # 156a
    if V["repro"] != "REPRO":
        V["fix156a"] = "NOT_JUDGED (repro %s)" % V["repro"]
    else:
        k1 = cls.get("K1"); e1 = eng.get("K1", {})
        engaged = bool(e1.get("uma_line") and e1.get("eng") == "1" and (e1.get("routed") or 0) > 0)
        if "C_K1" in P:
            off = cls.get("C_K1") == "OK" and eng.get("C_K1", {}).get("ignored") and not eng.get("C_K1", {}).get("eng")
        else:  # r157 dropped C_K1: the off path was proven byte-identical on the server (r156 run 50594423285, C_K1 == C)
            off = True; V["off_path_evidence"] = "r156 run 50594423285 (C_K1 == C, 'ignored' line)"
        if k1 == "OK" and not engaged:
            V["fix156a"] = "NOT_ENGAGED"
        elif k1 == "OK":
            V["fix156a"] = "FIX" if off else "FIX_OFFPATH_UNPROVEN"
        elif k1 in ("NAN", "BAD"):
            V["fix156a"] = "NOT_FIXED"
        elif k1 == "DRIFT":
            V["fix156a"] = "PARTIAL"
        else:
            V["fix156a"] = "INCONCLUSIVE (K1 %s)" % k1
        if "K2" in P or "K3" in P:
            V["attribution"] = {n: {"OK": "FIXES", "NAN": "BROKEN", "BAD": "BROKEN", "DRIFT": "DRIFT"}.get(cls.get(n), cls.get(n) or "not run")
                                for n in ("K2", "K3")}
    # regime
    reg = {}
    for n, ub in (("U2", 2), ("U4", 4), ("U8", 8), ("U9", 9), ("U16", 16)):
        if n in P:
            ref = P.get("C2") if n == "U2" and P.get("C2") else c8
            reg[ub] = cls.get(n) if cls.get(n) in ("NAN", "BAD") else fine(P[n], ref)
    u1 = P.get("U1024")
    if u1:  # r182 U_pb: identical to C at ub 1024 (KLD 0 vs this same-binary base)
        c1 = arm_class(u1, c8)
        reg[1024] = c1 if c1 in ("NAN", "ERROR", "FAULT") else ("FINE" if (f(u1.get("mean_kld")) or 0) <= 2e-3 else "DRIFT")
    V["regime"] = reg
    nanub = sorted(u for u, c in reg.items() if c in ("NAN", "BAD"))
    V["regime_text"] = ("U broken at ub %s; fine at ub %s" % (",".join(map(str, nanub)) or "-",
                                                             ",".join(str(u) for u, c in sorted(reg.items()) if c == "FINE") or "-"))
    # probes
    pr = {}
    for n in P:
        if n.startswith("P_"):
            ref = P.get("C_NOFA") if n == "P_NOFA" and P.get("C_NOFA") else c8
            c = arm_class(P[n], ref, aa)
            pr[n] = {"OK": "FIXES", "NAN": "BROKEN", "BAD": "BROKEN"}.get(c, c)
            knob = {"P_NOCOARSE": "GGML_O1_UMA_NO_COARSE", "P_PREFLOC": "GGML_O1_UMA_PREFLOC", "P_PREFETCH": "GGML_O1_UMA_PREFETCH"}.get(n)
            if knob and knob not in (P[n].get("probe_lines") or []):
                pr[n] = "NOT_ENGAGED"
    V["probes"] = pr
    V["probe_fixes"] = sorted(n for n, c in pr.items() if c == "FIXES" and n != "P_ALL")
    # tdump
    T = st.get("tdump", {})
    td = {"diverge": T.get("diverge"), "aa_identical": (T.get("aa") or {}).get("identical"), "first_logits_diff": (T.get("uc") or {}).get("first_logits_diff"),
          "first_token_diff": (T.get("uc") or {}).get("first_token_diff"), "nan_call_U": T.get("nan_call_U"), "nan_call_C": T.get("nan_call_C"),
          "error": T.get("error")}
    calls = T.get("calls") or {}
    td["calls"] = {c: {"class": r.get("class"), "first": r.get("first"), "nan_origin_U": r.get("nan_origin_U"), "ops": r.get("ops"),
                       "tok_this_run_identical": (r.get("tok_this_run") or {}).get("identical")} for c, r in calls.items()}
    wrong = None
    if calls:
        deepest = sorted(calls, key=lambda c: int(c))[0]
        r = calls[deepest]
        no = r.get("nan_origin_U") or {}
        if no.get("class") == "NAN_OP":
            wrong = {"call": int(deepest), "via": "NAN_OP", "op": no.get("op"), "name": no.get("name"), "type": no.get("type"), "ne": no.get("ne"),
                     "srcs": no.get("srcs")}
        elif r.get("class") == "OP" and r.get("first"):
            fr = r["first"]
            wrong = {"call": int(deepest), "via": "OP", "op": fr.get("op"), "name": fr.get("name"), "type": fr.get("type"), "ne": fr.get("ne"),
                     "rel_sum": fr.get("rel_sum")}
        elif r.get("class") in ("SRC_STALE",) or no.get("class") == "NAN_STALE":
            wrong = {"call": int(deepest), "via": "STALE", "src": (r.get("first") or no)}
        elif r.get("class") == "IDENTICAL" and T.get("diverge"):
            wrong = {"call": int(deepest), "via": "SYNC_SENSITIVE"}
        else:
            wrong = {"call": int(deepest), "via": "UNRESOLVED", "class": r.get("class"), "nan": no.get("class")}
    if td["aa_identical"] is False:
        td["note"] = "NONDET: C vs C_aa differ, node compare advisory"
    td["first_wrong_op"] = wrong
    V["tdump"] = td
    head = "%s | 156a: %s%s | %s | probes fixing: %s | first wrong op: %s" % (
        V["repro"], V.get("fix156a"), (" (K2 %s, K3 %s)" % (V["attribution"]["K2"], V["attribution"]["K3"])) if V.get("attribution") else "",
        V["regime_text"], (",".join(V["probe_fixes"]) or ("-" if pr else "not run")) if V["repro"] == "REPRO" else "n/a (no repro)",
        ("%s %s (%s, call %s)" % (wrong.get("op"), wrong.get("name"), wrong["via"], wrong["call"])) if wrong and wrong.get("op") else
        (wrong["via"] if wrong else ("no tdump divergence" if T.get("diverge") is False else "not run")))
    V["headline"] = head
    json.dump(V, open(os.path.join(out, "verdict157.json"), "w"), indent=1)
    L = ["# o1 r157 row 182 correction: GGML_CUDA_ENABLE_UNIFIED_MEMORY at -b/-ub 8 on gfx1151 ROCm r14.2, Qwen4-35B-A3B UD-Q4_K_XL", "",
         "**VERDICT: %s**" % head, "",
         "| arm | env / extra | ub | PPL | mean KLD (vs C ub1024) | same top p | class | UMA line | 156a line / routed | s |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for n, a in P.items():
        L.append("| %s | %s %s | %s | %s | %s | %s | %s | %s | %s / %s | %s |" % (
            n, json.dumps(a.get("env")), " ".join(a.get("extra") or []), a.get("ub"), a.get("ppl"), a.get("mean_kld"), a.get("same_top_p"),
            cls.get(n, "base"), a.get("uma_line"), a.get("eng"), a.get("routed"), a.get("s")))
    L += ["", "## tdump (-c %s -b 8 -ub 8, TD_OUT_FROM=%s)" % (st.get("ctx"), st.get("out_from")), "", "```", json.dumps(td, indent=1)[:12000], "```",
          "", "## verdict json", "", "```", json.dumps({k: v for k, v in V.items() if k not in ("tdump", "engagement")}, indent=1)[:8000], "```",
          "", "void: %s" % (V["void"] or "none"), "not run: %s" % (V["not_run"] or "none"), ""]
    open(os.path.join(out, "SUMMARY157.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1])
