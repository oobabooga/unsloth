#!/usr/bin/env python3
"""Criteria for probes/h3qk_probe.py (gfx1151): the MiniMax-H3 fused q/k RMSNorm + RoPE kernel on ROCm.

Defect at the base: the kernel cannot run on ROCm (the gate refuses it and a raw launch fails in the HIP JIT), and the
new tests fail. Fixed at the head: the new tests pass; on the card the gate admits the kernel, the raw launches
compile and the device check passes a form (eager rounding); when render arms ran: every head Auto arm (b) runs the
fused op on every render and no base (a) or kill-switch (k) arm does, b's s/step beats a's by >= 3% (medians), and
LPIPS of b1 against a1 <= 0.005. int8 (c / d / j) and batch-2 (p / q) arms are reported, not judged."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: MiniMax-H3 fused q/k RMSNorm + RoPE Triton kernel on ROCm (H3-Image)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu", "windows"]
FAM = "h3q"
NEW_TESTS = ("test_h3_qk_rope_rocm.py",)
GAIN = 0.03
LPIPS_BOUND = 0.005
FORMS = ("fused", "rope", "once_fused", "once_rope")


def _arms(head: dict) -> dict:
    return {k.split("_", 1)[1]: v for k, v in (head.get("arms") or {}).items()}


def _med(xs):
    return statistics.median(xs) if xs else None


def _per_step(rec: dict) -> list:
    steps = int((rec.get("params") or {}).get("steps") or 1)
    return [r["dit_window_s"] / steps for r in rec.get("renders") or [] if r.get("dit_window_s")]


def _fused_calls(row: dict) -> int:
    return sum(int(v) for k, v in (row.get("qk_stats") or {}).items() if k in FORMS)


def _stock_calls(row: dict) -> int:
    return sum(int(v) for k, v in (row.get("qk_stats") or {}).items() if k.endswith("stock"))


def _engaged_every_render(rec: dict) -> bool:
    rows = rec.get("renders") or []
    return bool(rows) and all(_fused_calls(r) > 0 for r in rows)


def _never(rec: dict) -> bool:
    return all(_fused_calls(r) == 0 for r in (rec.get("renders") or []) + (rec.get("warm") or []))


def _pair(head: dict, a: str, b: str) -> dict:
    sc = (head.get("scores") or {}).get(FAM) or {}
    for p in (sc.get("pairs") or []) + (sc.get("vs_ref") or []):
        if p.get("a") == f"{FAM}_{a}" and p.get("b") == f"{FAM}_{b}":
            return p
    return {}


def _steps(head: dict, side: str) -> list:
    return [m for t, r in _arms(head).items() if t[0] == side and r.get("verdict") == "ok"
            for m in [_med(_per_step(r))] if m is not None]


def _new_tests(o: dict) -> dict:
    cases = ((o.get("pytest") or {}).get("cases") or {})
    sel = {k: v for k, v in cases.items() if any(t[:-3] in k for t in NEW_TESTS)}
    return {"n": len(sel), "passed": sum(v == "passed" for v in sel.values()),
            "failed": sum(v == "failed" for v in sel.values()),
            "skipped": sum(v == "skipped" for v in sel.values())}


def _micro(o: dict) -> dict:
    return o.get("micro") or {}


def _requested(head: dict) -> list:
    return [t for t in ((head.get("args") or {}).get("arms") or "").split(",") if t]


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    out = []
    for name, o in (("base", base), ("head", head)):
        p = o.get("pytest") or {}
        out.append((f"{name} pytest ran", p.get("rc") not in (None, "timeout") and bool(p.get("cases")),
                    f"rc {p.get('rc')}, {len(p.get('cases') or {})} cases"))
        m = _micro(o)
        out.append((f"{name} on-card micro ran", m.get("verdict") == "ok", str(m.get("error") or m.get("verdict"))[:200]))
    out.append(("head ran on gfx1151", "gfx1151" in str(head.get("arch")), str(head.get("arch"))))
    arms = _arms(head)
    want = _requested(head)
    bad = [t for t in want if t not in arms or arms[t].get("verdict") != "ok" or not _per_step(arms[t])]
    out.append(("every timed arm rendered", not bad, f"{len(want)} arms, failed {bad}"))
    return out


def base_shows_defect(base: dict) -> bool:
    t = _new_tests(base)
    m = _micro(base)
    launches = m.get("raw_launch") or {}
    refused = m.get("triton_ok") is False and bool(launches) and not any(v.get("ok") for v in launches.values())
    return (t["n"] == 0 or t["failed"] > 0) and refused


def head_is_fixed(head: dict) -> bool:
    t = _new_tests(head)
    if t["n"] == 0 or t["failed"] or t["passed"] + t["skipped"] != t["n"]:
        return False
    m = _micro(head)
    launches = m.get("raw_launch") or {}
    check = (m.get("check") or {}).get("eager") or {}
    if not (m.get("triton_ok") and launches and all(v.get("ok") for v in launches.values())):
        return False
    if not (check.get("fused") or check.get("rope")):
        return False
    if not _requested(head):
        return True
    arms = _arms(head)
    bs = [r for k, r in arms.items() if k[0] == "b"]
    off = [r for k, r in arms.items() if k[0] in ("a", "k")]
    if not bs or not all(_engaged_every_render(r) for r in bs) or not all(_never(r) for r in off):
        return False
    a, b = _med(_steps(head, "a")), _med(_steps(head, "b"))
    if a is None or b is None or (a - b) / a < GAIN:
        return False
    lp = _pair(head, "b1", "a1").get("lpips_mean")
    return lp is not None and lp <= LPIPS_BOUND


def _fmt(x, nd = 3):
    return "-" if x is None else f"{x:.{nd}f}"


def table(obs: dict) -> str:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    rows = [f"new tests: base {_new_tests(base)}, head {_new_tests(head)}", ""]
    for name, o in (("base", base), ("head", head)):
        m = _micro(o)
        rows.append(f"micro {name}: triton_ok {m.get('triton_ok')}, rocm switch {m.get('rocm_qk_rope_enabled')}, "
                    f"raw launch {{{', '.join(f'{k}: ' + ('ok' if v.get('ok') else str(v.get('error'))[:120]) for k, v in (m.get('raw_launch') or {}).items())}}}")
        for rnd, c in (m.get("check") or {}).items():
            rows.append(f"  check {rnd}: {c}")
        if m.get("check_batch"):
            rows.append(f"  batch check: {m.get('check_batch')}")
        for shape, cells in (m.get("shapes") or {}).items():
            rows.append(f"  {shape}: " + "; ".join(
                f"{k} {v.get('median_ms', v.get('error'))} ms"
                + (f" eq {v.get('equal_to_stock')} diff {v.get('diff_elems')}" if "equal_to_stock" in v else "")
                + (f" oracle {v.get('oracle_err'):.4g}" if isinstance(v.get("oracle_err"), float) else "")
                for k, v in cells.items()))
    rows += ["", "| arm | tree | load | env | levers | fused calls / render | stock calls / render | s/step (median) | "
             "s/image | LPIPS vs a1 | identical vs a1 | max-abs vs a1 |", "|" + "---|" * 12]
    for tag, rec in _arms(head).items():
        ps = _per_step(rec)
        pi = [r["wall_s"] for r in rec.get("renders") or [] if r.get("wall_s")]
        p = _pair(head, tag, "a1") if tag != "a1" else {}
        env = ",".join(f"{k.replace('UNSLOTH_', '')}={v}" for k, v in (rec.get("env_extra") or {}).items()) or "-"
        rnd = rec.get("renders") or []
        rows.append(
            f"| {tag} | {rec.get('tree')} | {(rec.get('load_args') or {}).get('transformer_quant', 'auto')}"
            f"{' b2' if (rec.get('gen_args') or {}).get('batch_size') == 2 else ''} | {env} | "
            f"{','.join(rec.get('h3_levers') or [])[:100]} | {','.join(str(_fused_calls(r)) for r in rnd)} | "
            f"{','.join(str(_stock_calls(r)) for r in rnd)} | {_fmt(_med(ps), 4) if ps else rec.get('verdict')} | "
            f"{_fmt(_med(pi)) if pi else '-'} | {p.get('lpips_mean', '-') if p else '-'} | "
            f"{p.get('identical_all', '-') if p else '-'} | {p.get('maxabs', '-') if p else '-'} |")
    rows += ["", "| side | s/step per arm | median |", "|---|---|---|"]
    for side, name in (("a", "main Auto"), ("b", "head Auto"), ("k", "head Auto, kill switch"), ("c", "main int8"),
                       ("d", "head int8"), ("j", "head int8, kill switch"), ("p", "main Auto B=2"),
                       ("q", "head Auto B=2")):
        xs = _steps(head, side)
        if xs:
            rows.append(f"| {side} {name} | {', '.join(_fmt(x, 4) for x in xs)} | {_fmt(_med(xs), 4)} |")
    for x, y in (("b", "a"), ("k", "a"), ("d", "c"), ("j", "c"), ("q", "p")):
        mx, my = _med(_steps(head, x)), _med(_steps(head, y))
        if mx and my:
            rows.append(f"{x} vs {y}: {(my - mx) / my * 100:+.2f}% s/step")
    sc = (head.get("scores") or {}).get(FAM) or {}
    for p in sc.get("pairs") or []:
        rows.append(f"pair {p.get('a')} vs {p.get('b')}: LPIPS {p.get('lpips_mean')} (max {p.get('lpips_max')}), "
                    f"PSNR {p.get('psnr_mean')}, identical {p.get('identical_all')}, max-abs {p.get('maxabs')}")
    for tag, rec in _arms(head).items():
        if rec.get("qk_verdicts"):
            rows.append(f"{tag} device check: {str(rec.get('qk_verdicts'))[:600]}")
            rows.append(f"{tag} qk shapes: {str(rec.get('qk_shapes'))[:300]}")
            break
    return "\n".join(rows)
