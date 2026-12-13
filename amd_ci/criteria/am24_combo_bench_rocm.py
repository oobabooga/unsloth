#!/usr/bin/env python3
"""Criteria (unsloth-zoo #3681, merged): ROCm turns Inductor benchmark_combo_kernel off while combo kernels stay on.
Qwen3-0.6B full finetune and a random-weight Qwen3-MoE (30B-A3B expert sizes, LoRA on experts), torch.compile on,
every run a cold compile in a fresh process, gfx1151, base (merge parent) vs head (merge commit).

Regression mode. Head is WORSE than base when any of:
  * a case that finished at the base crashes, or gives non-finite losses, at the head
  * per-step losses differ from the base's by more than 2e-2 relative (a regrouping changes reduction order only)
  * steady step (median of steps 6+) median over runs is more than 3% above the base's AND above the base's slowest run
  * cold first step median is more than 10% above the base's AND above the base's slowest run
  * hard compile-error lines (InductorError, BackendCompilerFailed, LoweringException, CompilationError) appear at
    the head and not the base, or more Dynamo graph breaks / recompiles / unique graphs than the base

Gates: each state imported its own unsloth_zoo on a GPU; every base run finished; the option under test reads
benchmark_combo_kernel True at the base and False at the head (the change is engaged).
"""

from __future__ import annotations

import re

TITLE = "unsloth-zoo #3681: ROCm combo-kernel benchmark off, cold compile timing + loss parity on gfx1151 (SFTTrainer full FT + gpt-oss MoE train/decode)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu"]
_LOSS_TOL, _STEADY_TOL, _COLD_TOL = 2e-2, 0.03, 0.10
_HARD = re.compile(r"InductorError|BackendCompilerFailed|LoweringException|CompilationError|"
                   r"Dynamic shape on reduction dimension")


def _runs(o: dict) -> dict:
    return (o or {}).get("runs") or {}


def _done(a: dict) -> bool:
    return a.get("stage") == "done" and a.get("ok") is True and bool(a.get("finite"))


def _med(xs):
    xs = sorted(x for x in xs if isinstance(x, (int, float)))
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def _bench(o: dict, name: str):
    for runs in _runs(o).values():
        for a in runs:
            v = (a.get("compile_options_combo_on") or {}).get("benchmark_combo_kernel")
            if v is not None:
                return v
    return None


def _hard(a: dict) -> int:
    return sum(1 for ln in a.get("err_lines") or [] if _HARD.search(ln))


def _dyn(a: dict) -> tuple:
    d = a.get("dynamo") or {}
    st = d.get("stats") or {}
    return (d.get("graph_break_total"), sum((d.get("recompiles") or {}).values()) if isinstance(d.get("recompiles"), dict) else None,
            st.get("unique_graphs"))


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        runs = _runs(o)
        out.append((f"{name} ran training runs", bool(runs), ", ".join(f"{c}: {len(r)}" for c, r in runs.items())))
        for case, rs in runs.items():
            for i, a in enumerate(rs):
                f = str(a.get("unsloth_zoo_file") or "")
                out.append((f"{name}/{case}/r{i} imported the state's unsloth_zoo",
                            bool(f) and f.replace("\\", "/").startswith(ck.replace("\\", "/")),
                            f or f"not imported (stage={a.get('stage')}, rc={a.get('rc')}): {str(a.get('error'))[:300]}"))
                out.append((f"{name}/{case}/r{i} ran on a GPU", bool(a.get("device")), str(a.get("device"))))
    for case, rs in _runs(obs.get("base")).items():
        for i, a in enumerate(rs):
            out.append((f"base/{case}/r{i} finished with finite losses", _done(a),
                        str(a.get("error") or f"stage={a.get('stage')} rc={a.get('rc')}")[:400]))
    b, h = _bench(obs.get("base"), "base"), _bench(obs.get("head"), "head")
    out.append(("benchmark_combo_kernel: base True, head False (change engaged)", b is True and h is False,
                f"base={b} head={h}"))
    return out


def _rel(a: float, b: float) -> float:
    return abs(a - b) / (abs(b) + 1e-12)


def table(obs: dict) -> str:
    rows = ["| state | case | run | result | first step s | steady median s | load s | combo (calls/true/false/codegen/subk) | "
            "dynamo (breaks, recompiles, graphs) | hard err | err lines | peak GB | last loss |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    vers = None
    for name in ("base", "head"):
        for case, rs in _runs(obs.get(name)).items():
            for i, a in enumerate(rs):
                vers = vers or a.get("versions")
                c = a.get("combo") or {}
                res = "ok" if _done(a) else f"FAIL: {str(a.get('error') or a.get('stage'))[:160]}"
                ll = (a.get("losses") or [None])[-1]
                rows.append(f"| {name} | {case} | {i} | {res} | {a.get('first_step')} | {a.get('steady_median')} | "
                            f"{a.get('load_secs')} | {c.get('speedup_calls')}/{c.get('speedup_true')}/{c.get('speedup_false')}/"
                            f"{c.get('codegen_combo')}/{c.get('combo_subkernels')} | {_dyn(a)} | {_hard(a)} | "
                            f"{a.get('err_lines_n')} | {a.get('peak_mem_gb')} | {ll} |")
    for name in ("base", "head"):
        for case, rs in _runs(obs.get(name)).items():
            for i, a in enumerate(rs):
                rows.append(f"\n{name}/{case}/r{i} step_secs: {a.get('step_secs')}\n  losses: {a.get('losses')}")
                if "gen_secs" in a or "combo_train" in a:
                    rows.append(f"  gen_secs: {a.get('gen_secs')} combo_train: {a.get('combo_train')} combo_total: {a.get('combo')} "
                                f"gptoss_use_combo_kernels: {a.get('gptoss_use_combo_kernels')} {a.get('gptoss_fused_opts')} "
                                f"target_parameters: {a.get('target_parameters')}\n  gen_tokens: {a.get('gen_tokens')}")
    if vers:
        rows += ["", "Versions: " + ", ".join(f"{k}={v}" for k, v in vers.items())]
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    problems, notes = [], []
    br, hr = _runs(base), _runs(head)
    for case, brs in br.items():
        hrs = hr.get(case) or []
        bd = [a for a in brs if _done(a)]
        if not bd:
            continue
        hd = [a for a in hrs if _done(a)]
        if len(hd) < len(hrs) or not hd:
            bad = [a for a in hrs if not _done(a)]
            problems.append(f"{case}: {len(bad)} head run(s) failed: " + "; ".join(str(a.get("error") or a.get("stage"))[:300] for a in bad))
        if not hd:
            continue
        # loss parity vs base run 0, plus base A/A
        b0 = bd[0]["losses"]
        aa = max((max(_rel(x, y) for x, y in zip(a["losses"], b0)) for a in bd[1:]), default = None)
        worst = max(max(_rel(x, y) for x, y in zip(a["losses"], b0)) for a in hd)
        hh = max((max(_rel(x, y) for x, y in zip(a["losses"], hd[0]["losses"])) for a in hd[1:]), default = None)
        if worst > _LOSS_TOL:
            problems.append(f"{case}: head vs base loss max rel {worst:.2e} > {_LOSS_TOL}")
        notes.append(f"{case}: loss max rel head-vs-base {worst:.3e}, base A/A {aa}, head A/A {hh}")
        if all("gen_tokens" in a for a in bd + hd):
            b_same = all(a["gen_tokens"] == bd[0]["gen_tokens"] for a in bd)
            h_same = all(a["gen_tokens"] == hd[0]["gen_tokens"] for a in hd)
            hb = all(a["gen_tokens"] == bd[0]["gen_tokens"] for a in hd)
            notes.append(f"{case} greedy decode tokens: base runs identical {b_same}, head runs identical {h_same}, "
                         f"head == base {hb}")
            if b_same and h_same and not hb:
                first = next((i for i, (x, y) in enumerate(zip(hd[0]["gen_tokens"], bd[0]["gen_tokens"])) if x != y), None)
                notes.append(f"{case} decode diverges from base at token {first} (reduction-order change; judged by loss parity)")
        for key, tol, label in (("steady_median", _STEADY_TOL, "steady"), ("first_step", _COLD_TOL, "first step"),
                                ("gen_steady", _STEADY_TOL, "decode steady (32 tok)"), ("gen_first", _COLD_TOL, "decode first (cold)")):
            bv, hv = [a.get(key) for a in bd], [a.get(key) for a in hd]
            bm, hm = _med(bv), _med(hv)
            if bm is None or hm is None:
                continue
            delta = hm / bm - 1
            notes.append(f"{case} {label}: base {bv} (median {bm:.4g}) head {hv} (median {hm:.4g}), {delta:+.1%}")
            if delta > tol and hm > max(x for x in bv if isinstance(x, (int, float))):
                problems.append(f"{case} {label} slower at head: {delta:+.1%} (tol {tol:.0%}) and above base max")
        bh, hh2 = max(_hard(a) for a in bd), max(_hard(a) for a in hd)
        if hh2 > bh:
            problems.append(f"{case}: hard compile-error lines at head {hh2} vs base {bh}: " +
                            "; ".join(ln for a in hd for ln in a.get("err_lines") or [] if _HARD.search(ln))[:600])
        bdyn, hdyn = _dyn(bd[0]), _dyn(hd[0])
        for j, label in enumerate(("graph breaks", "recompiles", "unique graphs")):
            if isinstance(bdyn[j], int) and isinstance(hdyn[j], int) and hdyn[j] > bdyn[j]:
                problems.append(f"{case}: more {label} at head ({hdyn[j]} vs {bdyn[j]})")
        notes.append(f"{case} dynamo (breaks, recompiles, graphs): base {bdyn} head {hdyn}; combo base "
                     f"{bd[0].get('combo')} head {hd[0].get('combo')}")
    if problems:
        return True, "; ".join(problems) + ". Also: " + "; ".join(notes)
    return False, "; ".join(notes)
