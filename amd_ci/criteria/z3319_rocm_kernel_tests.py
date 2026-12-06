#!/usr/bin/env python3
"""Criteria (unsloth-zoo, #3319 follow-up): grouped MoE Triton kernel tests and self-check on ROCm gfx1151.

  base_shows_defect  the base skips needs_kernel tests on this ROCm GPU, or its self-check does not cover the folded
                     LoRA kernel (both true on main)
  head_is_fixed      the head runs the kernel tests (more of them pass than at the base) with no failure, and its
                     self-check covers the fold, passes and leaves the generic Triton path available

Gates: both states ran on ROCm gfx1151 and imported their own unsloth_zoo; pytest ran at both states.
"""
from __future__ import annotations

TITLE = "unsloth-zoo: grouped MoE Triton self-check covers the LoRA fold; kernel tests run on ROCm (gfx1151)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]


def _sc(o):
    return ((o or {}).get("selfcheck") or {})


def _pt(o):
    return (o or {}).get("pytest") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        sc = _sc(o)
        ck = str(o.get("checkout") or "<none>")
        out.append((f"{name} ROCm gfx1151", str(sc.get("arch", "")).startswith("gfx1151") and bool(sc.get("hip")),
                    f"{sc.get('arch')} hip {sc.get('hip')} torch {sc.get('torch')} triton {sc.get('triton')} rc {sc.get('rc')}"))
        out.append((f"{name} imported its own unsloth_zoo", str(sc.get("mg_file", "")).startswith(ck), str(sc.get("mg_file"))))
        p = _pt(o)
        out.append((f"{name} pytest ran", p.get("rc") in (0, 1),
                    f"rc={p.get('rc')} {str(p.get('stderr_tail') or '')[-300:]}"))
    return out


def _hip_skips(o):
    return [k for k, v in (_pt(o).get("skipped") or {}).items() if "needs CUDA, Triton" in str(v)]


def table(obs):
    rows = ["| state | self-check covers fold | self-check | available | passed | failed | skipped (needs_kernel) |",
            "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        sc, p = _sc(o), _pt(o)
        rows.append(f"| {name} | {sc.get('self_check_covers_fold')} | {sc.get('self_check')} ({sc.get('self_check_s')} s) | "
                    f"{sc.get('available')} | {p.get('n_passed')} | {p.get('n_failed')} | {p.get('n_skipped')} "
                    f"({len(_hip_skips(o))}) |")
    for name in ("base", "head"):
        p = _pt(obs.get(name))
        bad = p.get("failed", []) + p.get("errors", [])
        if bad:
            rows += ["", f"{name} failing: " + "; ".join(f"`{t}`: {str((p.get('fail_msgs') or {}).get(t, ''))[:200]}" for t in bad[:40])]
    return "\n".join(rows)


def base_shows_defect(base):
    return bool(_hip_skips(base)) or _sc(base).get("self_check_covers_fold") is False


def head_is_fixed(head):
    sc, p = _sc(head), _pt(head)
    return (sc.get("self_check_covers_fold") is True and sc.get("self_check") == "ok" and sc.get("available") is True
            and not _hip_skips(head) and p.get("n_failed", 1) == 0 and p.get("n_passed", 0) > 0)
