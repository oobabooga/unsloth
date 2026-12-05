#!/usr/bin/env python3
"""Accuracy criteria for probes/h3rdna_probe.py (gfx1151 Linux): MiniMax-H3-Image head int8 (RDNA W8A8, c) against
main's torchao int8 (b), both against main bf16 (a), 8 prompts with fixed seeds, 1024^2, 4 steps.

Pass: the paired per-prompt LPIPS difference c - b (each vs a) has a 95% t-interval upper bound <= +0.01 and no c
prompt is above 0.10. Also reported: teacher-forced DiT output error vs a per arm, and the per-layer activation path
error (each Linear's output against the float32 product of its own rotated input and dequantised weight)."""

from __future__ import annotations

import math
import statistics

TITLE = "gfx1151 Linux: H3-Image head int8 (RDNA W8A8) vs main torchao int8, LPIPS vs bf16 over 8 prompts"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu", "windows"]
FAM = "h3i"
NEW_TESTS = ("test_h3_image_rdna_w8a8.py", "test_h3_image_rocm_rdna_strided.py")
UPPER = 0.01
PROMPT_MAX = 0.10
# two-sided 95% t quantiles by degrees of freedom
_T = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def _arms(head: dict) -> dict:
    return {k.split("_", 1)[1]: v for k, v in (head.get("arms") or {}).items()}


def _rows(head: dict, a: str, b: str) -> dict:
    sc = (head.get("scores") or {}).get(FAM) or {}
    for p in (sc.get("pairs") or []) + (sc.get("vs_ref") or []):
        if p.get("a") == f"{FAM}_{a}" and p.get("b") == f"{FAM}_{b}":
            return {r["i"]: r for r in p.get("rows") or [] if r.get("lpips") is not None}
    return {}


def paired(head: dict) -> dict:
    b, c = _rows(head, "b1", "a1"), _rows(head, "c1", "a1")
    idx = sorted(set(b) & set(c))
    d = [c[i]["lpips"] - b[i]["lpips"] for i in idx]
    out = {"n": len(d), "idx": idx, "b": [b[i]["lpips"] for i in idx], "c": [c[i]["lpips"] for i in idx],
           "b_psnr": [b[i].get("psnr") for i in idx], "c_psnr": [c[i].get("psnr") for i in idx], "d": d}
    if len(d) >= 2:
        m, sd = statistics.mean(d), statistics.stdev(d)
        half = _T.get(len(d) - 1, 1.96) * sd / math.sqrt(len(d))
        out.update(mean = m, sd = sd, lo = m - half, hi = m + half,
                   b_mean = statistics.mean(out["b"]), c_mean = statistics.mean(out["c"]))
    return out


def _new_tests(o: dict) -> dict:
    cases = ((o.get("pytest") or {}).get("cases") or {})
    sel = {k: v for k, v in cases.items() if any(t[:-3] in k for t in NEW_TESTS)}
    return {"n": len(sel), "passed": sum(v == "passed" for v in sel.values()),
            "failed": sum(v == "failed" for v in sel.values())}


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    out = []
    for name, o in (("base", base), ("head", head)):
        p = o.get("pytest") or {}
        out.append((f"{name} pytest ran", p.get("rc") not in (None, "timeout") and bool(p.get("cases")),
                    f"rc {p.get('rc')}, {len(p.get('cases') or {})} cases"))
    out.append(("head ran on gfx1151", "gfx1151" in str(head.get("arch")), str(head.get("arch"))))
    arms = _arms(head)
    want = int((head.get("args") or {}).get("prompts") or 0)
    bad = [t for t in ("a1", "b1", "c1") if t not in arms or arms[t].get("verdict") != "ok"
           or len(arms[t].get("renders") or []) != want]
    out.append(("a1 / b1 / c1 rendered every prompt", not bad, f"{want} prompts, failed {bad}"))
    c = arms.get("c1") or {}
    out.append(("c1 ran the RDNA W8A8 path", int((c.get("w8a8_layers") or {}).get("rdna") or 0) > 0,
                str(c.get("w8a8_layers"))))
    out.append(("paired LPIPS rows for every prompt", paired(head)["n"] == want, f"{paired(head)['n']} of {want}"))
    return out


def base_shows_defect(base: dict) -> bool:
    t = _new_tests(base)
    return t["n"] == 0 or t["failed"] > 0


def head_is_fixed(head: dict) -> bool:
    p = paired(head)
    if "hi" not in p:
        return False
    return p["hi"] <= UPPER and max(p["c"]) <= PROMPT_MAX


def _f(x, nd = 4):
    return "-" if x is None else f"{x:.{nd}f}"


def _tf(rec: dict) -> dict:
    rows = rec.get("tf_rows") or []
    by: dict = {}
    for r in rows:
        for lf in r.get("leaves") or []:
            if "rel_l2" in lf:
                by.setdefault(r["step"], []).append(lf["rel_l2"])
    return {s: statistics.mean(v) for s, v in sorted(by.items())}


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    p = paired(head)
    rows = ["| prompt | LPIPS b (main int8) vs a | LPIPS c (head int8) vs a | c - b | PSNR b | PSNR c |",
            "|---|---|---|---|---|---|"]
    for k, i in enumerate(p["idx"]):
        rows.append(f"| {i} | {_f(p['b'][k])} | {_f(p['c'][k])} | {p['d'][k]:+.4f} | {p['b_psnr'][k]} | "
                    f"{p['c_psnr'][k]} |")
    if "mean" in p:
        rows.append(f"| mean | {_f(p['b_mean'])} | {_f(p['c_mean'])} | {p['mean']:+.4f} | | |")
        rows.append(f"\npaired c - b: mean {p['mean']:+.4f}, sd {p['sd']:.4f}, 95% CI [{p['lo']:+.4f}, {p['hi']:+.4f}] "
                    f"(bar: upper <= +{UPPER}); max c prompt {max(p['c']):.4f} (bar <= {PROMPT_MAX}); max b prompt "
                    f"{max(p['b']):.4f}")
    arms = _arms(head)
    rows += ["", "| arm | dit | layout | s/step (median) | teacher-forced DiT rel L2 vs a by step |", "|---|---|---|---|---|"]
    for tag in ("a1", "b1", "c1"):
        r = arms.get(tag) or {}
        rep = r.get("h3_report") or {}
        st = int((r.get("params") or {}).get("steps") or 1)
        ps = [x["dit_window_s"] / st for x in r.get("renders") or [] if x.get("dit_window_s")]
        tf = _tf(r)
        rows.append(f"| {tag} | {rep.get('transformer_quant')} | {rep.get('layout')} | "
                    f"{_f(statistics.median(ps)) if ps else '-'} | "
                    f"{', '.join(f's{k}: {v:.5f}' for k, v in tf.items()) or '-'} |")
    kinds = sorted({k for t in ("a1", "b1", "c1") for k in (((arms.get(t) or {}).get("layercmp") or {}).get("by_kind")
                                                            or {})})
    if kinds:
        rows += ["", "per-layer output rel L2 vs float32 (own input, dequantised weight), mean / max over layers:", "",
                 "| layer kind | a1 (bf16) | b1 (torchao int8) | c1 (RDNA W8A8) |", "|---|---|---|---|"]
        for k in kinds:
            cells = []
            for t in ("a1", "b1", "c1"):
                v = (((arms.get(t) or {}).get("layercmp") or {}).get("by_kind") or {}).get(k)
                cells.append(f"{v['mean']:.5f} / {v['max']:.5f}" if v else "-")
            rows.append(f"| {k} | " + " | ".join(cells) + " |")
        for t in ("b1", "c1"):
            lc = (arms.get(t) or {}).get("layercmp") or {}
            rows.append(f"\n{t} layercmp: call {lc.get('call')}, {lc.get('layers')} layers, types {lc.get('types')}, "
                        f"error {lc.get('error')}")
    return "\n".join(rows)
