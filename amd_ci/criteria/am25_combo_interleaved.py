#!/usr/bin/env python3
"""Criteria (diagnostic): interleaved bench / main / fix arms of the ROCm combo-kernel question on gfx1151.
bench = pre-#3681 (benchmark_combo_kernel True), main = #3681 merged (benchmark off, dynamic-reduction groups refused
on torch 2.10 - 2.13), fix = main + the candidate (only possibly-persistent dynamic reductions refused).
SFTTrainer Qwen3-0.6B full finetune, every run a cold compile (fresh Inductor / Triton / Unsloth / mega caches).

Reports per arm: cold first step, steady step (median of steps 11+), per-round ratios vs bench, loss parity vs bench
run 0 next to the bench A/A, combo groups formed, Dynamo graphs / breaks / recompiles, hard compile errors.
head_is_worse flags the fix arm when: a run fails; loss rel diff vs bench exceeds 2x the bench A/A (floor 5e-3);
steady median > bench's slowest run and > 1% above bench median; first step median above main's slowest run and
> 10% above main's median; more graph breaks / recompiles / graphs than bench; hard compile errors."""

from __future__ import annotations

import re

TITLE = "ROCm combo kernels: interleaved bench / main / fix (SFT full FT, cold compile + steady step) on gfx1151"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "exclusive_gpu"]
_HARD = re.compile(r"InductorError|BackendCompilerFailed|LoweringException|CompilationError|"
                   r"Dynamic shape on reduction dimension")


def _runs(o):
    return (o or {}).get("runs") or {}


def _done(a):
    return a.get("stage") == "done" and a.get("ok") is True and bool(a.get("finite"))


def _med(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def _rel(a, b):
    return abs(a - b) / (abs(b) + 1e-12)


def _dyn(a):
    d = a.get("dynamo") or {}
    st = d.get("stats") or {}
    rc = d.get("recompiles")
    return (d.get("graph_break_total"), sum(rc.values()) if isinstance(rc, dict) else None, st.get("unique_graphs"))


def _hard(a):
    return sum(1 for ln in a.get("err_lines") or [] if _HARD.search(ln))


def gates(obs):
    out = []
    h = obs.get("head") or {}
    runs = _runs(h)
    trees = h.get("trees") or {}
    out.append(("head ran all three arms", all(runs.get(k) for k in ("bench", "main", "fix")),
                ", ".join(f"{k}: {len(v)}" for k, v in runs.items()) or str(h.get("error"))))
    out.append(("bench tree has benchmark forced True", (trees.get("bench") or {}).get("bench_forced_subs") == 1,
                str(trees.get("bench"))))
    for arm, rs in runs.items():
        want = str((trees.get(arm) or {}).get("dst") or (trees.get(arm) or {}).get("src") or "").replace("\\", "/")
        for i, a in enumerate(rs):
            f = str(a.get("unsloth_zoo_file") or "").replace("\\", "/")
            out.append((f"{arm}/r{i} imported its own unsloth_zoo", bool(want) and f.startswith(want), f or str(a.get("error"))[:300]))
            out.append((f"{arm}/r{i} ran on a GPU", bool(a.get("device")), str(a.get("device"))))
            out.append((f"{arm}/r{i} finished", _done(a), str(a.get("error") or a.get("stage"))[:300]))
        bv = {(a.get("compile_options_combo_on") or {}).get("benchmark_combo_kernel") for a in rs}
        exp = {True} if arm == "bench" else {False}
        out.append((f"{arm} benchmark_combo_kernel == {exp}", bv == exp, str(bv)))
    return out


def summary(head):
    runs = _runs(head)
    lines = []
    bench = [a for a in runs.get("bench") or [] if _done(a)]
    b0 = bench[0]["losses"] if bench else None
    aa = max((max(_rel(x, y) for x, y in zip(a["losses"], b0)) for a in bench[1:]), default = None) if bench else None
    stats = {}
    for arm in ("bench", "main", "fix"):
        rs = [a for a in runs.get(arm) or [] if _done(a)]
        if not rs:
            continue
        st = [a.get("steady_median") for a in rs]
        fs = [a.get("first_step") for a in rs]
        loss = max(max(_rel(x, y) for x, y in zip(a["losses"], b0)) for a in rs) if b0 else None
        combo = [(a.get("combo") or {}).get("codegen_combo") for a in rs]
        stats[arm] = {"steady": st, "first": fs, "steady_med": _med(st), "first_med": _med(fs), "loss": loss,
                      "combo": combo, "dyn": [_dyn(a) for a in rs], "hard": max(_hard(a) for a in rs)}
        lines.append(f"{arm}: steady {st} median {_med(st):.4f} (min {min(st):.4f} max {max(st):.4f}); first step {fs} "
                     f"median {_med(fs):.2f}; loss max rel vs bench r0 {loss}; combo kernels {combo}; dynamo "
                     f"{stats[arm]['dyn'][0]}; hard errs {stats[arm]['hard']}")
    lines.append(f"bench A/A loss max rel {aa}")
    for arm in ("main", "fix"):
        if arm in stats and "bench" in stats:
            n = min(len(stats[arm]["steady"]), len(stats["bench"]["steady"]))
            ratios = [stats[arm]["steady"][i] / stats["bench"]["steady"][i] - 1 for i in range(n)]
            lines.append(f"{arm} vs bench steady per round: " + ", ".join(f"{r:+.2%}" for r in ratios) +
                         f"; median-of-medians {stats[arm]['steady_med'] / stats['bench']['steady_med'] - 1:+.2%}")
    return stats, aa, lines


def table(obs):
    h = obs.get("head") or {}
    rows = [f"Order: {h.get('order')}", "", "| arm | run | result | first step s | steady median s | steady mean s | combo groups (res) | "
            "dynamo (breaks, recompiles, graphs) | hard | peak GB | last loss |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    vers = None
    for arm, rs in _runs(h).items():
        for i, a in enumerate(rs):
            vers = vers or a.get("versions")
            c = a.get("combo") or {}
            res = "ok" if _done(a) else f"FAIL: {str(a.get('error') or a.get('stage'))[:160]}"
            rows.append(f"| {arm} | {i} | {res} | {a.get('first_step')} | {a.get('steady_median')} | "
                        f"{round(a.get('steady_mean') or 0, 4)} | {c.get('speedup_calls')}/{c.get('speedup_true')}/"
                        f"{c.get('codegen_combo')} | {_dyn(a)} | {_hard(a)} | {a.get('peak_mem_gb')} | "
                        f"{(a.get('losses') or [None])[-1]} |")
    rows.append("")
    rows += summary(h)[2]
    for arm, rs in _runs(h).items():
        for i, a in enumerate(rs):
            rows.append(f"\n{arm}/r{i} groups: {(a.get('combo') or {}).get('groups')}\n  step_secs: {a.get('step_secs')}"
                        f"\n  losses: {a.get('losses')}")
    if vers:
        rows += ["", "Versions: " + ", ".join(f"{k}={v}" for k, v in vers.items())]
    return "\n".join(rows)


def head_is_worse(base, head):
    stats, aa, lines = summary(head)
    problems = []
    runs = _runs(head)
    for arm in ("fix",):
        bad = [a for a in runs.get(arm) or [] if not _done(a)]
        if bad or arm not in stats:
            problems.append(f"{arm}: failed runs {len(bad)}")
            continue
        s, b, m = stats[arm], stats.get("bench"), stats.get("main")
        if b:
            tol = max(5e-3, 2 * (aa or 0))
            if s["loss"] is not None and s["loss"] > tol:
                problems.append(f"fix loss rel {s['loss']:.2e} > {tol:.2e}")
            if s["steady_med"] > max(b["steady"]) and s["steady_med"] > 1.01 * b["steady_med"]:
                problems.append(f"fix steady {s['steady_med']:.4f} above bench max {max(b['steady']):.4f}")
            for j, label in enumerate(("graph breaks", "recompiles", "graphs")):
                x, y = s["dyn"][0][j], b["dyn"][0][j]
                if isinstance(x, int) and isinstance(y, int) and x > y:
                    problems.append(f"fix more {label} ({x} vs {y})")
        if m and s["first_med"] > max(m["first"]) and s["first_med"] > 1.10 * m["first_med"]:
            problems.append(f"fix first step {s['first_med']:.2f} above main max {max(m['first']):.2f}")
        if s["hard"]:
            problems.append(f"fix hard compile errors {s['hard']}")
    return bool(problems), "; ".join(problems + lines)
