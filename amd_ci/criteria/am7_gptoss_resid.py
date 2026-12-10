#!/usr/bin/env python3
"""Criteria (unsloth-zoo PR 3549): bnb 4-bit gpt-oss experts keep a bf16 residual stream in bf16 training, on
gfx1151 ROCm, base (merge parent) vs head (merge commit).

Regression mode. Head is WORSE than base when any of:
  * a case that finished at the base crashes, or gives non-finite losses, at the head
  * a case's per-step losses differ from the base's by more than 2e-2 relative, or the step-0 grad norm by 5e-2
  * the change is not live at the head: a bnb 4-bit experts forward in training with bf16 input returns other
    than bf16 in a default arm, or other than float32 in an fp32res arm (the kill switch)
  * an fp32res arm at the head does not reproduce the base's default arm (1e-3 relative): the kill switch must
    restore the old behaviour
  * a test that ran at the base fails at the head, or a test only the head has fails there

Gates (non-vacuity): each state imported its own unsloth_zoo and ran on a GPU; the base's direct:4bit case finished
and its experts forward was observed (training, bf16 input).
"""

from __future__ import annotations

TITLE = "unsloth-zoo PR 3549: gpt-oss bnb 4-bit bf16 residual on gfx1151 ROCm, base vs head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
_LOSS_TOL, _GRAD_TOL, _KS_TOL = 2e-2, 5e-2, 1e-3


def _cases(o):
    return (o or {}).get("train") or {}


def _done(a):
    return a.get("stage") == "done" and a.get("ok") is True and bool(a.get("finite"))


def _bnb_out(a):
    """Output dtypes of bnb 4-bit experts forwards (the zoo's patched class) with bf16 input, in training."""
    outs = set()
    for k in (a.get("experts_seen") or {}):
        cls, i, o = k.split("|")
        if i == "in=torch.bfloat16" and cls.endswith(":bnb"):
            outs.add(o[len("out="):])
    return outs


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        cases = _cases(o)
        out.append((f"{name} ran training cases", bool(cases), f"{len(cases)} cases"))
        for case, a in cases.items():
            f = str(a.get("unsloth_zoo_file") or "")
            out.append((f"{name}/{case} imported the state's unsloth_zoo", bool(f) and f.startswith(ck),
                        f or f"not imported (stage={a.get('stage')}, rc={a.get('rc')}): {str(a.get('error'))[:200]}"))
            out.append((f"{name}/{case} ran on a GPU", bool(a.get("device")), str(a.get("device"))))
    d = _cases(obs.get("base")).get("direct:4bit") or {}
    out.append(("base/direct:4bit finished", _done(d), d.get("error") or f"stage={d.get('stage')}"))
    out.append(("base/direct:4bit experts forward observed (bf16 in, training)", bool(_bnb_out(d)),
                str(d.get("experts_seen"))))
    return out


def _rel(a, b):
    return abs(a - b) / (abs(b) + 1e-12)


def table(obs):
    rows = ["| state | case | result | experts forwards (class / in / out: calls) | losses | step-0 grad norm |",
            "|---|---|---|---|---|---|"]
    vers = None
    for name in ("base", "head", "merge"):
        for case, a in _cases(obs.get(name)).items():
            vers = vers or a.get("versions")
            res = "ok" if _done(a) else f"FAIL: {str(a.get('error') or a.get('stage'))[:160]}"
            ls = "[" + ", ".join(f"{x:.5f}" for x in a.get("losses") or []) + "]"
            seen = "; ".join(f"{k.split('|')[0].rsplit('.', 1)[-1]} {k.split('|')[1]} {k.split('|')[2]}: {v}"
                             for k, v in (a.get("experts_seen") or {}).items())
            rows.append(f"| {name} | {case} | {res} | {seen or '-'} | {ls} | {a.get('grad_norm_step0')} |")
    for name in ("base", "head", "merge"):
        p = (obs.get(name) or {}).get("pytest")
        if p and p.get("selected"):
            rows.append(f"\n{name} pytest: passed {p.get('n_passed')}, failed {p.get('n_failed')}, skipped {p.get('n_skipped')}")
    if vers:
        rows += ["", "Versions: " + ", ".join(f"{k}={v}" for k, v in vers.items())]
    return "\n".join(rows)


def head_is_worse(base, head):
    problems, notes = [], []
    hc, bc = _cases(head), _cases(base)
    for case, b in bc.items():
        h = hc.get(case) or {}
        if not _done(b):
            notes.append(f"{case} did not finish at the base either ({str(b.get('error'))[:160]}): not judged")
            continue
        if not _done(h):
            problems.append(f"{case} finished at the base but not at the head: {h.get('error') or h.get('stage')}")
            continue
        worst = max(_rel(x, y) for x, y in zip(h["losses"], b["losses"]))
        gr = _rel(h.get("grad_norm_step0") or 0.0, b.get("grad_norm_step0") or 0.0)
        if worst > _LOSS_TOL or gr > _GRAD_TOL:
            problems.append(f"{case}: loss max rel {worst:.2e} (tol {_LOSS_TOL}), grad norm rel {gr:.2e} (tol {_GRAD_TOL})")
        else:
            notes.append(f"{case}: loss max rel vs base {worst:.2e}, grad norm rel {gr:.2e}")
        if case.endswith(":4bit") or case.endswith(":fp32res"):
            want = "torch.float32" if case.endswith(":fp32res") else "torch.bfloat16"
            hb, bb = _bnb_out(h), _bnb_out(b)
            if hb and hb != {want}:
                problems.append(f"{case}: head bnb experts training output {sorted(hb)}, expected {want}")
            elif hb:
                notes.append(f"{case}: head bnb experts output {sorted(hb)} (base {sorted(bb)})")
            else:
                notes.append(f"{case}: no bnb 4-bit experts forward with bf16 input observed (path not taken)")
        if case.endswith(":fp32res"):
            bd = bc.get(case.rsplit(":", 1)[0]) or {}
            if _done(bd):
                ks = max(_rel(x, y) for x, y in zip(h["losses"], bd["losses"]))
                (problems if ks > _KS_TOL else notes).append(
                    f"{case}: head kill switch vs base default loss max rel {ks:.2e} (tol {_KS_TOL})")
    bp, hp = base.get("pytest") or {}, head.get("pytest") or {}
    bf = set(bp.get("failed", [])) | set(bp.get("errors", []))
    hf = set(hp.get("failed", [])) | set(hp.get("errors", []))
    new = sorted(hf - bf)
    if new:
        problems.append("failing at the head (not at the base): " + ", ".join(f"`{n.split('::')[-1]}`" for n in new))
    if bf & hf:
        notes.append("failing at BOTH states (pre-existing): " + ", ".join(f"`{n.split('::')[-1]}`" for n in sorted(bf & hf)))
    if hp.get("selected"):
        notes.append(f"head pytest: {hp.get('n_passed')} passed, {hp.get('n_failed')} failed, {hp.get('n_skipped')} skipped")
    if problems:
        return True, "; ".join(problems) + (". Also: " + "; ".join(notes) if notes else "")
    return False, "; ".join(notes)
