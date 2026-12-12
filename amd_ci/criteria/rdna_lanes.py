#!/usr/bin/env python3
"""Criteria for probes/rdna_lanes_probe.py: RDNA W8A8 GEMM discarded lanes redirected to index 0 (ZERO_TAIL).

Gates prove the harness measured what it claims (every process ok, each arm imported its own tree, the head arm
engaged ZERO_TAIL, outputs bit-identical). Diagnostic: KEEP / KILL is read from the tables."""

from __future__ import annotations

import statistics

TITLE = "RDNA W8A8 GEMM: redirect discarded lanes to index 0 (micro + Qwen-Image-2.1 INT8 e2e)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]


def _runs(head: dict, prefix: str) -> list:
    return [r for k, r in sorted((head.get("runs") or {}).items()) if k.startswith(prefix)]


def _hashes(head: dict) -> set:
    return {tuple(x.get("hash") or []) for r in (head.get("runs") or {}).values() for x in r.get("renders", [])}


def gates(obs: dict) -> list:
    head = obs.get("head") or {}
    parts = str(head.get("parts") or "").split(",")
    out = [("probe finished", head.get("verdict") == "ok", str(head.get("verdict"))[:200])]
    if "micro" in parts:
        m = head.get("micro") or {}
        out.append(("micro ok", bool(m.get("ok")), str(m.get("error"))[:300]))
        out.append(("micro head source has ZERO_TAIL", bool(m.get("has_zero_tail")), ""))
        out.append(("micro exact set bit-identical + no OOB store", bool(m.get("exact_all_equal")),
                    str(len(m.get("exact") or []))))
        out.append(("micro timed outputs equal", bool(m.get("timing")) and all(t.get("equal") for t in m["timing"]), ""))
    if "e2e" in parts:
        runs = head.get("runs") or {}
        bad = [k for k, r in runs.items() if not r.get("ok")]
        out.append(("every e2e process ok", not bad and len(runs) >= 4, ",".join(bad) or str(len(runs))))
        out.append(("base arm has no ZERO_TAIL", all(not r.get("has_zero_tail") for r in _runs(head, "r_base")), ""))
        out.append(("head arm engaged ZERO_TAIL", all(r.get("zero_tail") and (r.get("zt_calls") or {}).get("on", 0) > 0
                                                       for r in _runs(head, "r_head")),
                    str([r.get("zt_calls") for r in _runs(head, "r_head")])))
        rep = lambda r: r.get("report") or {}  # noqa: E731
        out.append(("native RDNA int8 path ran", all(rep(r).get("today_calls", 0) + rep(r).get("tile_calls", 0) > 0
                                                     for r in runs.values()), ""))
        hs = _hashes(head)
        out.append(("identical image hash across every render", len(hs) == 1, str(hs)[:300]))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (every arm runs in the head state's probe)"


def _med(v: list) -> str:
    v = [x for x in v if isinstance(x, (int, float))]
    if not v:
        return "-"
    return f"{statistics.median(v):.4f} [{min(v):.4f}-{max(v):.4f}] n={len(v)}"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    L = []
    m = head.get("micro")
    if m:
        L.append(f"micro: {m.get('gpu')} {m.get('arch')} torch {m.get('torch')} triton {m.get('triton')}")
        L.append("| family | M | N | K | tile | cfg | base ms | head ms | head/base | A/A base2/base | equal |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for t in m.get("timing") or []:
            ms = t["ms"]
            L.append(f"| {t['family']} | {t['m']} | {t['n']} | {t['k']} | {t['tile']} | {'x'.join(map(str, t['cfg']))} | "
                     f"{ms['base']:.4f} | {ms['head']:.4f} | {t['head_over_base']:.4f} | {t['aa']:.4f} | {t['equal']} |")
        bad = [e for e in m.get("exact") or [] if not (e["equal_main"] and e["guard_clean"] and e["pad_equal"])]
        L.append(f"exact cases {len(m.get('exact') or [])}, failing {len(bad)}: {bad[:5]}")
        L.append(f"main==reference_mm in {sum(e['main_eq_ref'] for e in m.get('exact') or [])} cases (info)")
    runs = head.get("runs") or {}
    if runs:
        L.append("")
        L.append("| proc | arm | load s | r1 wall | r1 s/step(3+) | r2 wall | r2 s/step(3+) | hash |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, r in runs.items():
            rs = r.get("renders") or []
            cells = []
            for i in range(2):
                x = rs[i] if i < len(rs) else {}
                cells += [str(x.get("wall_s")), str(x.get("s_per_step_from3"))]
            L.append(f"| {k} | {r.get('arm')} | {r.get('load_s')} | {' | '.join(cells)} | "
                     f"{(rs[0].get('hash') if rs else None)} |")
        for arm in ("base", "head"):
            rr = _runs(head, f"r_{arm}")
            for i in range(2):
                v = [r["renders"][i].get("s_per_step_from3") for r in rr if len(r.get("renders") or []) > i]
                L.append(f"{arm} render{i + 1} s/step(3+): {_med(v)}")
        for k, r in runs.items():
            if not r.get("ok"):
                L.append(f"{k} error: {r.get('error')} {str(r.get('traceback'))[-1500:]}")
            else:
                L.append(f"{k} step_s r1 {(r.get('renders') or [{}])[0].get('step_s')} sched {r.get('scheduler')}")
    return "\n".join(L)
