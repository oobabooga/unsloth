#!/usr/bin/env python3
"""Criteria for probes/h3rdna_probe.py on the WINDOWS gfx1151 runners (torchao is Studio's stub there, so main refuses
explicit int8 and runs no b arm; c is judged against main Auto only). MiniMax-H3-Image int8 on the RDNA W8A8 kernels.

Defect at the base: no RDNA route for H3-Image (the new tests fail there: the module is absent). Fixed at the head: the
new tests pass; every head explicit int8 arm (c) holds native W8A8 Linears on the RDNA kernels and launches the RDNA
GEMM; no main arm does; c's s/step beats both main Auto (a, bf16) and main explicit int8 (b) by >= 1.10x; LPIPS of c
against a <= 0.08; the shared Q / K / V quant engages in c and switching it off (e) renders bit-identical images.
Auto (d) is reported, not judged here (the Auto switch is decided from the table)."""

from __future__ import annotations

import statistics

TITLE = "gfx1151 Windows: MiniMax-H3-Image int8 on the RDNA W8A8 kernels (hosted INT8-ConvRot DiT read natively)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu", "windows"]
# Windows main refuses explicit int8 (torchao is the stub): no b arms; c is judged against a only
FAM = "h3i"
NEW_TESTS = ("test_h3_image_rdna_w8a8.py", "test_h3_image_rocm_rdna_strided.py")
SPEEDUP = 1.10
LPIPS_BOUND = 0.08


def _arms(head: dict) -> dict:
    return {k.split("_", 1)[1]: v for k, v in (head.get("arms") or {}).items()}


def _med(xs):
    return statistics.median(xs) if xs else None


def _per_step(rec: dict) -> list:
    steps = int((rec.get("params") or {}).get("steps") or 1)
    return [r["dit_window_s"] / steps for r in rec.get("renders") or [] if r.get("dit_window_s")]


def _per_image(rec: dict) -> list:
    return [r["wall_s"] for r in rec.get("renders") or [] if r.get("wall_s")]


def _first(rec: dict):
    w = rec.get("warm") or []
    if rec.get("load_s") is None or not w or not w[0].get("wall_s"):
        return None
    return float(rec["load_s"]) + float(w[0]["wall_s"])


def _peak(rec: dict):
    xs = [r.get("alloc_gib") for r in (rec.get("renders") or []) + (rec.get("warm") or []) if r.get("alloc_gib")]
    return max(xs + [rec.get("load_alloc_gib") or 0]) if xs else rec.get("load_alloc_gib")


def _rss(rec: dict):
    xs = [r.get("rss_gib") for r in (rec.get("renders") or []) + (rec.get("warm") or []) if r.get("rss_gib")]
    xs.append((rec.get("load_mem") or {}).get("rss_gib") or 0)
    return max(xs) if xs else None


def _count(rec: dict, key: str) -> int:
    return sum(int(r.get(key) or 0) for r in (rec.get("renders") or []) + (rec.get("warm") or []))


def _rdna_layers(rec: dict) -> int:
    return int((rec.get("w8a8_layers") or {}).get("rdna") or 0)


def _pair(head: dict, a: str, b: str) -> dict:
    sc = (head.get("scores") or {}).get(FAM) or {}
    for p in (sc.get("pairs") or []) + (sc.get("vs_ref") or []):
        if p.get("a") == f"{FAM}_{a}" and p.get("b") == f"{FAM}_{b}":
            return p
    return {}


def _side(head: dict, side: str, fn) -> list:
    return [v for t, r in _arms(head).items() if t[0] == side and t[0] != "W" and r.get("verdict") == "ok"
            for v in [fn(r)] if v is not None]


def _steps(head: dict, side: str) -> list:
    return _side(head, side, lambda r: _med(_per_step(r)))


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
    want = [t for t in (head.get("args") or {}).get("arms", "").split(",") if t]
    bad = [t for t in want if t not in arms or arms[t].get("verdict") != "ok" or not _per_step(arms[t])]
    out.append(("every timed arm rendered", bool(want) and not bad, f"{len(want)} arms, failed {bad}"))
    return out


def base_shows_defect(base: dict) -> bool:
    t = _new_tests(base)
    return t["n"] == 0 or t["failed"] > 0


def head_is_fixed(head: dict) -> bool:
    t = _new_tests(head)
    if t["n"] == 0 or t["failed"] or t["passed"] != t["n"]:
        return False
    arms = _arms(head)
    cs = [r for k, r in arms.items() if k[0] == "c"]
    mains = [r for k, r in arms.items() if k[0] in ("a", "b")]
    if len(cs) < 2 or not all(_rdna_layers(r) > 0 and _count(r, "rdna_eager_mm_calls") > 0 for r in cs):
        return False
    if any(_rdna_layers(r) for r in mains):
        return False
    a, c = _med(_steps(head, "a")), _med(_steps(head, "c"))
    if None in (a, c) or a / c < SPEEDUP:
        return False
    lp = _pair(head, "c1", "a1").get("lpips_mean")
    if lp is None or lp > LPIPS_BOUND:
        return False
    if not all(_count(r, "rdna_shared_qkv_calls") > 0 for r in cs):
        return False
    return bool(_pair(head, "e1", "c1").get("identical_all"))


def _fmt(x, nd = 3):
    return "-" if x is None else f"{x:.{nd}f}"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    rows = [f"new tests: base {_new_tests(obs.get('base') or {})}, head {_new_tests(head)}", "",
            "| arm | tree | load | env | dit / reason | layout | levers | native RDNA Linears | RDNA GEMM calls | "
            "rotq calls | shared-QKV calls | s/step | s/image | load s | first image s | peak alloc GiB | peak RSS GiB | "
            "LPIPS vs a1 | max-abs vs a1 |",
            "|" + "---|" * 19]
    for tag, rec in _arms(head).items():
        rep = rec.get("h3_report") or {}
        ps, pi, fi = _per_step(rec), _per_image(rec), _first(rec)
        p = _pair(head, tag, "a1") if tag != "a1" else {}
        env = ",".join(f"{k.replace('UNSLOTH_', '')}={v}" for k, v in (rec.get("env_extra") or {}).items()) or "-"
        rows.append(
            f"| {tag} | {rec.get('tree')} | {(rec.get('load_args') or {}).get('transformer_quant', 'auto')} | {env} | "
            f"{rep.get('transformer_quant')} / {str(rep.get('transformer_quant_reason'))[:90]} | {rep.get('layout')} | "
            f"{','.join(rec.get('h3_levers') or [])[:120]} | {_rdna_layers(rec)} | {_count(rec, 'rdna_eager_mm_calls')} | "
            f"{_count(rec, 'rdna_rotq_calls')} | {_count(rec, 'rdna_shared_qkv_calls')} | "
            f"{_fmt(_med(ps), 4) if ps else rec.get('verdict')} | {_fmt(_med(pi)) if pi else '-'} | {rec.get('load_s')} | "
            f"{_fmt(fi, 1) if fi else '-'} | {_fmt(_peak(rec), 1)} | {_fmt(_rss(rec), 1)} | "
            f"{p.get('lpips_mean', '-') if p else '-'} | {p.get('maxabs', '-') if p else '-'} |")
    a, b, c, d, e = (_steps(head, s) for s in "abcde")
    rows += ["", "| side | s/step per arm | median |", "|---|---|---|"]
    for name, xs in (("a main Auto", a), ("b main int8", b), ("c head int8", c), ("d head Auto", d),
                     ("e head int8, shared QKV off", e)):
        rows.append(f"| {name} | {', '.join(_fmt(x, 4) for x in xs)} | {_fmt(_med(xs), 4)} |")
    if _med(c) and _med(a) and _med(b):
        rows.append(f"\nc vs a: {_med(a) / _med(c):.3f}x, c vs b: {_med(b) / _med(c):.3f}x (bar {SPEEDUP}x)")
    if _med(c) and _med(e):
        rows.append(f"shared QKV (c vs e): {(_med(e) - _med(c)) / _med(e) * 100:+.2f}% per step")
    if _med(d) and _med(a):
        aa = max(a) - min(a) if len(a) > 1 else None
        rows.append(f"Auto d vs a: {_med(a) / _med(d):.3f}x; A/A band of a: {_fmt(aa, 4)} s/step")
    for x, y in (("a2", "a1"), ("c2", "c1"), ("e1", "c1"), ("e2", "c2"), ("d1", "a1"), ("c1", "b1")):
        p = _pair(head, x, y)
        if p:
            rows.append(f"pair {x} vs {y}: LPIPS {p.get('lpips_mean')} (max {p.get('lpips_max')}), PSNR "
                        f"{p.get('psnr_mean')}, identical {p.get('identical_all')}, max-abs {p.get('maxabs')}")
    return "\n".join(rows)
