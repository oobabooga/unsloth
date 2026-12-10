#!/usr/bin/env python3
"""Criteria (post-merge health check): tiny bf16 LoRA SFT of a text-only Inkling-2 Mini fake and tiny Qwen3-MoE on
gfx1151, pre-merge (base) vs current main (head) unsloth + unsloth-zoo. Diagnostic: the numbers are the result.

Head WORSE when a run finished at base but not at head, its losses differ by more than 2e-2 relative at any step,
or its median step time is above base by more than 15% and more than the spread across repeats."""

from __future__ import annotations

TITLE = "Inkling-2 Mini text + Qwen3-MoE tiny LoRA SFT on gfx1151: pre-merge vs main"
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu"]
DIAGNOSTIC = True
_LOSS_TOL = 2e-2


def _runs(o):
    return (o or {}).get("runs") or {}


def _done(r):
    return r.get("stage") == "done" and r.get("ok") is True and bool(r.get("finite"))


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        ut = (o.get("unsloth_tree") or {})
        out.append((f"{name} unsloth tree at the wanted commit", bool(ut.get("ok")), f"{ut.get('want')} got {ut.get('got')}"))
        out.append((f"{name} ran SFT cells", bool(_runs(o)), f"{len(_runs(o))} runs"))
        for k, r in _runs(o).items():
            zf, uf = str(r.get("unsloth_zoo_file") or ""), str(r.get("unsloth_file") or "")
            out.append((f"{name}/{k} imported its own unsloth_zoo + unsloth",
                        zf.startswith(ck) and uf.startswith(str(ut.get("path") or "<none>")), f"zoo={zf} unsloth={uf}"))
    return out


def _med(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


def table(obs):
    rows = ["| state | run | result | loss first / last | grad norm first / last | median step s | peak VRAM MiB |",
            "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for k, r in _runs(obs.get(name)).items():
            if _done(r):
                ls, gn = r["losses"], r["grad_norms"]
                rows.append(f"| {name} | {k} | ok | {ls[0]:.4f} / {ls[-1]:.4f} | {gn[0]} / {gn[-1]} | "
                            f"{r.get('median_step_s'):.4f} | {r.get('peak_vram_mib')} |")
            else:
                rows.append(f"| {name} | {k} | FAIL stage={r.get('stage')} rc={r.get('rc')}: {str(r.get('error'))[:150]} | | | | |")
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for k, r in list(_runs(o).items())[:1]:
            rows.append(f"\n{name}: unsloth={r.get('unsloth_file')} unsloth_zoo={r.get('unsloth_zoo_file')} versions={r.get('versions')}")
    return "\n".join(rows)


def head_is_worse(base, head):
    problems, notes = [], []
    bm, hm = _runs(base), _runs(head)
    for k, b in bm.items():
        h = hm.get(k) or {}
        if not _done(b):
            notes.append(f"{k}: did not finish at base ({b.get('error') or b.get('stage')})")
            continue
        if not _done(h):
            problems.append(f"{k}: finished at base, not at head: {h.get('error') or h.get('stage')}")
            continue
        rel = max(abs(x - y) / (abs(y) + 1e-12) for x, y in zip(h["losses"], b["losses"]))
        same = h["losses"] == b["losses"]
        (problems if rel > _LOSS_TOL else notes).append(f"{k}: losses {'bitwise equal' if same else f'max rel {rel:.2e}'}")
        if b["losses"][-1] >= b["losses"][0] or h["losses"][-1] >= h["losses"][0]:
            notes.append(f"{k}: loss did not fall (base {b['losses'][0]:.4f}->{b['losses'][-1]:.4f}, head {h['losses'][0]:.4f}->{h['losses'][-1]:.4f})")
    for model in sorted({k.split("#")[0] for k in bm}):
        bt = [r.get("median_step_s") for k, r in bm.items() if k.startswith(model + "#") and _done(r)]
        ht = [r.get("median_step_s") for k, r in hm.items() if k.startswith(model + "#") and _done(r)]
        if bt and ht:
            b0, h0 = _med(bt), _med(ht)
            spread = max(bt + ht) - min(bt + ht)
            msg = f"{model}: median step base {b0:.4f}s head {h0:.4f}s (reps base {bt}, head {ht})"
            (problems if (h0 > b0 * 1.15 and h0 - b0 > (max(bt) - min(bt))) else notes).append(msg)
    if problems:
        return True, "; ".join(problems) + (". Also: " + "; ".join(notes) if notes else "")
    return False, "; ".join(notes)
