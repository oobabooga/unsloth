#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ182.py: verdict for QUEUE_VERIFY row 182 from r182ci.py's out dir (r182_status.json + rows182.jsonl).

  python summ182.py OUT_DIR      -> OUT_DIR/SUMMARY182.md + OUT_DIR/verdict182.json, prints the summary
  python summ182.py --selftest   -> synthetic cases, exit 0 when every expected verdict comes back

Gates (fixed before the run):
  engagement  every U arm's log has "GGML_CUDA_ENABLE_UNIFIED_MEMORY is set, allocating device memory as managed", no C arm has it;
              otherwise that comparison is VOID
  which_right (vs the CPU-only reference, wiki.test.raw, -c 16384, one chunk), per batch mode pb (ub 1024) and db (ub 8):
              UMA_WRONG  KLD_U > max(3 x KLD_C, KLD_C + 0.01) or PPL_U / PPL_C > 1.02 or same-top-p(U) < same-top-p(C) - 2 pp
              C_WRONG    the mirror image
              EQUAL      |KLD_U - KLD_C| <= max(0.25 x KLD_C, 2e-3, 3 x A/A) and |same-top-p delta| <= 1 pp
              else INCONCLUSIVE; overall = UMA_WRONG if any mode says so, EQUAL if both do
              reference = ROCm without the variable (fallback when the CPU base failed): DIFFERS_UNREFERENCED / EQUAL only
  text        server pairs (shipped bin): md5 per (scenario, turn); degenerate = distinct char-16-gram ratio < 0.6 where C >= 0.75
              MTP split: off pair differs -> BASE (the model path itself), only the MTP pair differs -> MTP_ONLY
  bisect      tdump182 first diverging call (A/A must be identical, else NONDET) and the first differing node class
              (OP / SRC_STATE / SRC_STALE); identical under the per-node callback but divergent without it -> SYNC_SENSITIVE
  fix         a probe knob FIXES when U + knob gives the C token stream and logits bit for bit (knob engaged)
"""
import json, os, sys

UMA_REQ = ("U_mtp", "U_off", "U_s", "B_U_mtp")


def load_rows(out):
    p = os.path.join(out, "rows182.jsonl")
    rows = []
    if os.path.exists(p):
        for ln in open(p, encoding="utf-8"):
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    return rows


def text_pairs(rows):
    by = {}
    end = {}
    for r in rows:
        if r.get("status") == "ok":
            by.setdefault(r["arm"], {})[(r["scen"], r.get("turn", 0))] = r
        elif r.get("status") == "end":
            end[r["arm"]] = r
    res = {}
    for c, u in (("C_mtp", "U_mtp"), ("C_off", "U_off"), ("C_s", "U_s"), ("B_C_mtp", "B_U_mtp")):
        if c not in by or u not in by:
            continue
        keys = sorted(set(by[c]) & set(by[u]))
        diff = [k for k in keys if by[c][k]["md5"] != by[u][k]["md5"]]
        degen = [k for k in keys if (by[u][k].get("degen") is not None and by[u][k]["degen"] < 0.6
                                     and (by[c][k].get("degen") or 0) >= 0.75)]
        eng_ok = bool(end.get(u, {}).get("uma_line")) and not end.get(c, {}).get("uma_line")
        acc = lambda a: [by[a][k].get("draft_acc") and round(by[a][k]["draft_acc"] / max(1, by[a][k].get("draft_n") or 1), 3) for k in keys]  # noqa: E731
        res[c + "/" + u] = {"compared": len(keys), "differ": len(diff), "differ_keys": ["%s.%s" % k for k in diff],
                            "u_degenerate": ["%s.%s" % k for k in degen], "engaged": eng_ok, "acc_c": acc(c), "acc_u": acc(u),
                            "fault_lines": end.get(u, {}).get("fault", 0) + end.get(c, {}).get("fault", 0),
                            "degen_c": [by[c][k].get("degen") for k in keys], "degen_u": [by[u][k].get("degen") for k in keys]}
    return res


def judge_mode(kc, ku, aa):
    if not kc or not ku or kc.get("mean_kld") is None or ku.get("mean_kld") is None:
        return "NOT_RUN"
    if not ku.get("uma_line") or kc.get("uma_line"):
        return "VOID_ENGAGEMENT"
    KC, KU = kc["mean_kld"], ku["mean_kld"]
    pc, pu = kc.get("ppl"), ku.get("ppl")
    tc, tu = kc.get("same_top_p"), ku.get("same_top_p")
    noise = abs((aa or {}).get("mean_kld", KC) - KC) if aa and aa.get("mean_kld") is not None else 0.0
    if KU > max(3 * KC, KC + 0.01) or (pc and pu and pu / pc > 1.02) or (tc is not None and tu is not None and tu < tc - 2):
        return "UMA_WRONG"
    if KC > max(3 * KU, KU + 0.01) or (pc and pu and pc / pu > 1.02) or (tc is not None and tu is not None and tc < tu - 2):
        return "C_WRONG"
    if abs(KU - KC) <= max(0.25 * KC, 2e-3, 3 * noise) and (tc is None or tu is None or abs(tu - tc) <= 1):
        return "EQUAL"
    return "INCONCLUSIVE"


def judge(st, rows):
    v = {"void": list(st.get("void") or []), "not_run": list(st.get("not_run") or [])}
    tp = text_pairs(rows)
    v["text"] = tp
    k = st.get("kld") or {}
    ref = st.get("kld_ref")
    v["kld_ref"] = ref
    modes = {}
    for m in ("pb", "db"):
        j = judge_mode(k.get("C_" + m), k.get("U_" + m), k.get("C_pb_aa") if m == "pb" else None)
        if ref == "rocm_C" and j not in ("NOT_RUN", "VOID_ENGAGEMENT"):
            ku = k.get("U_" + m) or {}
            j = "EQUAL" if (ku.get("mean_kld") or 0) <= 2e-3 and (ku.get("same_top_p") or 100) >= 99 else "DIFFERS_UNREFERENCED"
        modes[m] = j
    v["kld_modes"] = modes
    ms = set(modes.values())
    if "UMA_WRONG" in ms:
        wr = "UMA_WRONG"
    elif ms == {"EQUAL"}:
        wr = "EQUAL"
    elif "C_WRONG" in ms:
        wr = "C_WRONG"
    elif "DIFFERS_UNREFERENCED" in ms:
        wr = "DIFFERS_UNREFERENCED"
    elif ms <= {"NOT_RUN", "VOID_ENGAGEMENT"}:
        wr = "NOT_RUN"
    else:
        wr = "INCONCLUSIVE"
    # text evidence can settle "which is right" when KLD did not run: degenerate U text with clean C text
    main = tp.get("C_mtp/U_mtp") or tp.get("B_C_mtp/B_U_mtp") or {}
    if wr in ("NOT_RUN", "INCONCLUSIVE", "DIFFERS_UNREFERENCED") and any(p.get("u_degenerate") and p.get("engaged") for p in tp.values()):
        wr += "+U_TEXT_DEGENERATE"
    v["which_right"] = wr
    off = tp.get("C_off/U_off")
    if off and main:
        v["mtp_split"] = "BASE" if off["differ"] else ("MTP_ONLY" if main.get("differ") else "NO_DIFF")
    else:
        v["mtp_split"] = "NOT_RUN"
    sm = tp.get("C_s/U_s")
    v["small_argv_repro"] = None if not sm else bool(sm["differ"])
    v["text_engagement_ok"] = all(p["engaged"] for p in tp.values()) if tp else None
    # bisection
    T = st.get("tdump") or {}
    b = {"diverge": T.get("diverge")}
    for sz in ("small", "studio"):
        if sz in T and "aa" in T[sz]:
            b[sz] = {"aa_identical": T[sz]["aa"]["identical"], "uc_identical": T[sz]["uc"]["identical"],
                     "first_logits_diff": T[sz]["uc"]["first_logits_diff"], "first_token_diff": T[sz]["uc"]["first_token_diff"],
                     "prefill_calls": T[sz]["uc"].get("prefill_calls")}
    sz = T.get("diverge")
    if sz and not T[sz]["aa"]["identical"]:
        b["nondet"] = True
    if T.get("filter"):
        b["filter_first"] = T["filter"].get("first"); b["filter_class"] = T["filter"].get("class")
    b["sync_sensitive"] = bool(T.get("sync_sensitive"))
    alls = sorted((kk for kk in T if kk.startswith("all_")), key=lambda s: -int(s.split("_")[1]))
    for kk in alls:
        b[kk] = {"class": T[kk].get("class"), "first": T[kk].get("first"), "ops": T[kk].get("ops")}
    culprit = None
    for kk in sorted(alls, key=lambda s: int(s.split("_")[1])):  # the earliest call that has a classified first difference
        if T[kk].get("class") in ("OP", "SRC_STALE", "SRC_STATE") and T[kk].get("first"):
            f = T[kk]["first"]
            culprit = {"call": f["call"], "class": T[kk]["class"], "name": f["name"], "op": f["op"], "type": f["type"], "ne": f["ne"],
                       "consumer": f.get("consumer")}
            if T[kk]["class"] != "SRC_STATE":
                break
    b["culprit"] = culprit
    v["bisect"] = b
    # probes
    P = st.get("probe") or {}
    v["probe"] = {n: {"identical": r.get("identical"), "token_identical": r.get("token_identical"), "engaged": r.get("engaged"),
                      "first_logits_diff": r.get("first_logits_diff")} for n, r in P.items()}
    fixes = [n for n, r in P.items() if r.get("identical") and r.get("engaged")]
    v["fixes"] = fixes
    srv = [r for r in rows if r.get("arm", "").startswith("B_U_mtp_") and r.get("status") == "ok"]
    bc = {(r["scen"], r.get("turn", 0)): r["md5"] for r in rows if r.get("arm") == "B_C_mtp" and r.get("status") == "ok"}
    if srv:
        v["probe_server_identical"] = all(bc.get((r["scen"], r.get("turn", 0))) == r["md5"] for r in srv)
    # ops
    O = st.get("ops") or {}
    v["ops_u_only_fails"] = {op: o.get("u_only_fails") for op, o in O.items() if o.get("u_only_fails")}
    # final
    if v["void"] and not tp and not k:
        verdict = "VOID"
    elif v["text_engagement_ok"] is False and wr in ("NOT_RUN", "INCONCLUSIVE"):
        verdict = "VOID_ENGAGEMENT"
    elif wr.startswith("UMA_WRONG") or wr.endswith("U_TEXT_DEGENERATE"):
        verdict = "UMA_WRONG"
    elif wr == "EQUAL":
        verdict = "UMA_BENIGN" if not any(p.get("u_degenerate") for p in tp.values()) else "UMA_KLD_EQUAL_BUT_TEXT_DEGENERATE"
    elif wr == "C_WRONG":
        verdict = "C_WRONG"
    else:
        verdict = "INCONCLUSIVE"
    v["verdict"] = verdict
    rec = []
    if verdict in ("UMA_WRONG", "UMA_KLD_EQUAL_BUT_TEXT_DEGENERATE"):
        if "NO_COARSE" in fixes:
            rec.append("FIX (ggml-cuda.cu ggml_cuda_device_malloc): do not apply hipMemAdviseSetCoarseGrain to managed buffers on "
                       "integrated GPUs (keep it for dGPU), as an r15 pin with the variable's own kill switch")
        if "D2D_DEFAULT" in fixes:
            rec.append("FIX: pass cudaMemcpyDefault for same-device copies when unified memory is on (cpy.cu contiguous + 2D, concat.cu, "
                       "solve_tri.cu, argsort.cu, buffer cpy_tensor / cpy_tensor_async), extending the existing cpy.cu 2D fix")
        if "XNACK" in fixes:
            rec.append("FIX/guard: managed memory on gfx1151 needs XNACK (page-fault migration): Studio sets HSA_XNACK=1 with the variable, "
                       "or does not set the variable")
        if "NOFUSION" in fixes:
            rec.append("a fused HIP kernel mis-reads managed memory: bisect GGML_CUDA fusion paths for the culprit op below")
        if not fixes:
            rec.append("GUARD (Studio llama_cpp.py, the _unified_memory_for_launch branch): do not set GGML_CUDA_ENABLE_UNIFIED_MEMORY on "
                       "ROCm APUs for hybrid / QSA models (or at all) until the op below is fixed; prefer the Vulkan backend or a "
                       "partial offload when the weights outgrow the carve-out")
        if culprit:
            rec.append("first wrong step: call %s %s %s (%s %s) class %s" % (culprit["call"], culprit["op"], culprit["name"],
                                                                              culprit["type"], culprit["ne"], culprit["class"]))
    elif verdict == "UMA_BENIGN":
        rec.append("no bug: the managed path only changes rounding (KLD vs CPU equal to C's); keep the variable, close row 182")
    v["recommend"] = rec
    return v


def render(v):
    L = ["# Row 182: GGML_CUDA_ENABLE_UNIFIED_MEMORY on gfx1151 ROCm r14.2, Qwen4-35B-A3B UD-Q4_K_XL", "",
         "**VERDICT: %s**  (which is right: %s, KLD ref: %s, modes %s; MTP split: %s; small argv reproduces: %s)" % (
             v["verdict"], v["which_right"], v["kld_ref"], v["kld_modes"], v["mtp_split"], v["small_argv_repro"]), ""]
    for r in v["recommend"]:
        L.append("- " + r)
    L += ["", "## Server text pairs", "", "| pair | compared | differ | U degenerate | engaged | MTP acc C | MTP acc U |", "|---|---|---|---|---|---|---|"]
    for k, p in v["text"].items():
        L.append("| %s | %d | %d | %s | %s | %s | %s |" % (k, p["compared"], p["differ"], ",".join(p["u_degenerate"]) or "-", p["engaged"],
                                                          p["acc_c"], p["acc_u"]))
    L += ["", "## Bisection", "", "```", json.dumps(v["bisect"], indent=1)[:5000], "```", "", "## Probes", "", "```",
          json.dumps(v["probe"], indent=1)[:3000], "```", "", "ops with U-only failures: %s" % (v["ops_u_only_fails"] or "none"),
          "", "void: %s" % (v["void"] or "none"), "not run: %s" % (v["not_run"] or "none")]
    return "\n".join(L) + "\n"


def summarize(out):
    st = json.load(open(os.path.join(out, "r182_status.json"), encoding="utf-8"))
    v = judge(st, load_rows(out))
    json.dump(v, open(os.path.join(out, "verdict182.json"), "w"), indent=1)
    md = render(v)
    open(os.path.join(out, "SUMMARY182.md"), "w").write(md)
    return v, md


# ------------------------------------------------------------------ self-test
def _rows(diff_off=True, degen=True, eng=True):
    rows = []
    for arm in ("C_mtp", "U_mtp", "C_off", "U_off", "C_s", "U_s"):
        u = arm.startswith("U")
        for sc, t in (("d16k", 0), ("chat", 0), ("chat", 1), ("chat", 2)):
            bad = u and (sc == "d16k" or t == 2) and (diff_off or arm == "U_mtp")
            rows.append({"arm": arm, "status": "ok", "scen": sc, "turn": t, "md5": ("bad%s%d" % (sc, t)) if bad else ("good%s%d" % (sc, t)),
                         "degen": 0.21 if (bad and degen and sc == "d16k") else 0.97, "draft_n": 500, "draft_acc": 370 if bad else 150})
        rows.append({"arm": arm, "status": "end", "uma_line": u and eng, "fault": 0})
    return rows


def _st(kc=0.004, ku=0.09, kdb=(0.005, 0.11), ref="cpu", tdump=True, cls="OP", op="GATED_DELTA_NET", fixes=("NO_COARSE",),
        aa_ident=True, sync=False, uma_line=True):
    k = {"REF": {"rc": 0}, "C_pb": {"mean_kld": kc, "ppl": 6.10, "same_top_p": 95.0, "uma_line": False},
         "U_pb": {"mean_kld": ku, "ppl": 6.10 * (1 + 3 * ku), "same_top_p": 95.0 - 100 * ku, "uma_line": uma_line},
         "C_db": {"mean_kld": kdb[0], "ppl": 6.11, "same_top_p": 94.8, "uma_line": False},
         "U_db": {"mean_kld": kdb[1], "ppl": 6.11 * (1 + 3 * kdb[1]), "same_top_p": 94.8 - 100 * kdb[1], "uma_line": uma_line},
         "C_pb_aa": {"mean_kld": kc, "ppl": 6.10, "same_top_p": 95.0, "uma_line": False}}
    st = {"void": [], "not_run": [], "kld": k, "kld_ref": ref}
    if tdump:
        uc = {"identical": False, "first_logits_diff": {"call": 18, "kind": "d", "pos": 16003}, "first_token_diff": {"call": 40},
              "prefill_calls": 16}
        st["tdump"] = {"small": {"aa": {"identical": aa_ident}, "uc": uc}, "diverge": "small", "sync_sensitive": sync,
                       "filter": {"class": "OP", "first": {"call": 18, "name": "linear_attn_out-0"}},
                       "all_18": {"class": cls, "first": {"call": 18, "seq": 7, "name": "node_31", "op": op, "type": "f32", "ne": "128,1,32,1",
                                                          "consumer": {"name": "x", "op": op}}, "ops": {op: 12}}}
        st["probe"] = {n: {"identical": n in fixes, "token_identical": n in fixes, "engaged": True} for n in ("NO_COARSE", "D2D_DEFAULT", "XNACK", "NOFUSION")}
    return st


def selftest():
    cases = [
        ("uma_wrong_fix_coarse", _st(), _rows(), {"verdict": "UMA_WRONG", "which_right": "UMA_WRONG", "fixes": ["NO_COARSE"], "mtp_split": "BASE"}),
        ("uma_wrong_nofix_guard", _st(fixes=()), _rows(), {"verdict": "UMA_WRONG", "fixes": []}),
        ("benign", _st(kc=0.004, ku=0.0045, kdb=(0.005, 0.0052), tdump=False), _rows(degen=False),
         {"verdict": "UMA_BENIGN", "which_right": "EQUAL"}),
        ("kld_equal_text_degenerate", _st(kc=0.004, ku=0.0045, kdb=(0.005, 0.0052), tdump=False), _rows(),
         {"verdict": "UMA_KLD_EQUAL_BUT_TEXT_DEGENERATE"}),
        ("mtp_only", _st(), _rows(diff_off=False), {"mtp_split": "MTP_ONLY"}),
        ("engagement_void", _st(uma_line=False, tdump=False), _rows(eng=False), {"verdict": "VOID_ENGAGEMENT"}),
        ("rocm_ref_fallback", _st(ref="rocm_C", tdump=False), _rows(degen=False), {"which_right": "DIFFERS_UNREFERENCED", "verdict": "INCONCLUSIVE"}),
        ("rocm_ref_plus_degenerate_text", _st(ref="rocm_C", tdump=False), _rows(), {"verdict": "UMA_WRONG"}),
        ("c_wrong", _st(kc=0.08, ku=0.004, kdb=(0.09, 0.005), tdump=False), _rows(degen=False), {"verdict": "C_WRONG"}),
        ("src_stale_class", _st(cls="SRC_STALE", op="VIEW"), _rows(), {"culprit_class": "SRC_STALE"}),
        ("nondet_aa", _st(aa_ident=False), _rows(), {"nondet": True}),
        ("sync_sensitive", _st(sync=True), _rows(), {"sync_sensitive": True}),
        ("void_nothing", {"void": ["model: DL_FAIL"], "not_run": []}, [], {"verdict": "VOID"}),
    ]
    bad = 0
    for name, st, rows, exp in cases:
        v = judge(st, rows)
        got = {"verdict": v["verdict"], "which_right": v["which_right"], "fixes": v["fixes"], "mtp_split": v["mtp_split"],
               "culprit_class": (v["bisect"].get("culprit") or {}).get("class"), "nondet": v["bisect"].get("nondet", False),
               "sync_sensitive": v["bisect"].get("sync_sensitive")}
        ok = all(got[k] == e for k, e in exp.items())
        bad += not ok
        print("%-32s %s %s" % (name, "PASS" if ok else "FAIL", "" if ok else json.dumps({k: got[k] for k in exp})))
        render(v)
    # cmp182 classification on synthetic node dumps
    import tempfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cmp182
    hdr = "call\tseq\trole\tname\top\ttype\tne\tsum\tasum\tamax\tnnan\thash\n"
    base = [(0, 1, "node", "a", "MUL_MAT", "h1"), (0, 2, "src0", "a", "MUL_MAT", "h1"), (0, 2, "src1", "kv", "VIEW", "hk"),
            (0, 2, "node", "b", "GATED_DELTA_NET", "h2"), (0, 3, "node", "c", "ADD", "h3")]
    def wr(rows):
        f = tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False)
        f.write(hdr)
        for c, s, r, n, o, h in rows:
            f.write("%d\t%d\t%s\t%s\t%s\tf32\t4,1,1,1\t1.0\t1.0\t1.0\t0\t%s\n" % (c, s, r, n, o, h))
        f.close(); return f.name
    A = wr(base)
    tests = [("OP", [(0, 1, "node", "a", "MUL_MAT", "h1"), (0, 2, "src0", "a", "MUL_MAT", "h1"), (0, 2, "src1", "kv", "VIEW", "hk"),
                     (0, 2, "node", "b", "GATED_DELTA_NET", "X"), (0, 3, "node", "c", "ADD", "Y")], "GATED_DELTA_NET"),
             ("SRC_STATE", [(0, 1, "node", "a", "MUL_MAT", "h1"), (0, 2, "src0", "a", "MUL_MAT", "h1"), (0, 2, "src1", "kv", "VIEW", "X"),
                            (0, 2, "node", "b", "GATED_DELTA_NET", "X"), (0, 3, "node", "c", "ADD", "Y")], "VIEW"),
             ("SRC_STALE", [(0, 1, "node", "a", "MUL_MAT", "h1"), (0, 2, "src0", "a", "MUL_MAT", "X"), (0, 2, "src1", "kv", "VIEW", "hk"),
                            (0, 2, "node", "b", "GATED_DELTA_NET", "X"), (0, 3, "node", "c", "ADD", "Y")], "MUL_MAT"),
             ("IDENTICAL", base, None),
             ("SHAPE", base[:2] + [(0, 2, "src1", "kv", "CPY", "hk")] + base[3:], None)]
    for cls, rows, op in tests:
        r = cmp182.nodes(A, wr(rows))
        ok = r["class"] == cls and (op is None or r["first"]["op"] == op)
        if cls == "SRC_STATE":
            ok = ok and r["first"]["consumer"]["op"] == "GATED_DELTA_NET"
        bad += not ok
        print("%-32s %s %s" % ("cmp182 " + cls, "PASS" if ok else "FAIL", "" if ok else json.dumps(r)[:300]))
    n = len(cases) + len(tests)
    print("selftest %d/%d" % (n - bad, n))
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "--selftest":
        sys.exit(selftest())
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    v, md = summarize(sys.argv[1])
    print(md)
