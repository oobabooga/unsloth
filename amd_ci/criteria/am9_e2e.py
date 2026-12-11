#!/usr/bin/env python3
"""Criteria: end-to-end QLoRA / GGUF LoRA smokes with offload_layers on gfx1151, base (both repos at the merge base)
vs head (both repos at main). REGRESSION when a cell that finished at the base fails at the head, or its losses /
step-1 grad norm drift past tolerance."""
from __future__ import annotations

TITLE = "gfx1151: QLoRA + GGUF LoRA smokes with offload_layers, unsloth + unsloth-zoo base vs head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
_LOSS_TOL, _GRAD_TOL = 3e-2, 1e-1


def _cells(o):
    return (o or {}).get("cells") or {}


def _done(c):
    return c.get("stage") == "done" and bool(c.get("finite"))


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        cs = _cells(o)
        out.append((f"{name} ran cells", bool(cs), f"{sorted(cs)} zoo={o.get('zoo_sha')} {o.get('error') or ''}"))
        for k, c in cs.items():
            f = str(c.get("unsloth_file") or "")
            out.append((f"{name}/{k} imported the state's unsloth", bool(f) and f.startswith(ck),
                        f or f"stage={c.get('stage')} rc={c.get('rc')} {str(c.get('error'))[:300]}"))
            z = str(c.get("unsloth_zoo_file") or "")
            if f:
                out.append((f"{name}/{k} imported the state's unsloth_zoo clone", bool(z) and z.startswith(str(o.get("zoo_dir"))),
                            z or "unsloth_zoo not imported"))
    if not any(_done(c) for c in _cells(obs.get("base")).values()):
        out.append(("base finished at least one cell", False, "no base cell finished: nothing to compare"))
    return out


def _rel(a, b):
    return abs(a - b) / (abs(b) + 1e-12)


def table(obs):
    rows = ["| state | cell | result | load s | swap load/peft/step1/end | step s (first, median) | losses (first, last) | peak MiB | zoo |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for k, c in sorted(_cells(o).items()):
            st = c.get("step_s") or []
            ls = c.get("losses") or []
            med = sorted(st[1:])[len(st[1:]) // 2] if len(st) > 1 else None
            res = "ok" if _done(c) else f"FAIL {c.get('stage')}: {str(c.get('error'))[:160]}"
            sw = "/".join(str(len(c.get(x) or [])) for x in ("swap_load", "swap_peft", "swap_after_step1", "swap_end"))
            rows.append(f"| {name} | {k} | {res} | {c.get('load_s')} | {sw} | {st[0] if st else ''}, {med} | "
                        f"{', '.join(f'{x:.4f}' for x in (ls[:1] + ls[-1:]))} | {c.get('peak_alloc_mib')} | {str(o.get('zoo_sha'))[:10]} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    problems, notes = [], []
    hc = _cells(head)
    for k, b in _cells(base).items():
        h = hc.get(k) or {}
        if not _done(b):
            notes.append(f"{k}: base did not finish ({str(b.get('error') or b.get('stage'))[:160]}), head "
                         f"{'finished' if _done(h) else 'did not finish either'}")
            continue
        if not _done(h):
            problems.append(f"{k} finished at the base but not at the head: {str(h.get('error') or h.get('stage'))[:300]}")
            continue
        n = min(len(b["losses"]), len(h["losses"]))
        worst = max((_rel(h["losses"][i], b["losses"][i]) for i in range(n)), default = 0.0)
        g = _rel((h.get("grad_norms") or [0])[0], (b.get("grad_norms") or [0])[0])
        if worst > _LOSS_TOL or g > _GRAD_TOL:
            problems.append(f"{k}: loss max rel {worst:.2e} (tol {_LOSS_TOL}), step-1 grad norm rel {g:.2e} (tol {_GRAD_TOL})")
        else:
            notes.append(f"{k}: loss max rel {worst:.2e}, grad norm rel {g:.2e}")
    if problems:
        return True, "; ".join(problems) + (". Also: " + "; ".join(notes) if notes else "")
    return False, "; ".join(notes)
