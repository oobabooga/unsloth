#!/usr/bin/env python3
"""Criteria (unsloth-zoo, ROCm grouped GEMM layout gate): no regression on gfx1151.

  head_is_worse  a test that passes (or is absent) at the base fails at the head, a test fails at the head that
                 the base also ran and passed, or the head's self-check fails / disables the Triton path

Gates: both states ran on ROCm gfx1151 and imported their own unsloth_zoo; pytest ran at both states.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from z3319_rocm_kernel_tests import gates as _gates, table as _table  # noqa: E402

TITLE = "unsloth-zoo: ROCm grouped GEMM layout gate, gfx1151 kernel tests and self-check"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]


def gates(obs):
    return _gates(obs)


def table(obs):
    return _table(obs)


def head_is_worse(base, head):
    hp, bp = head.get("pytest") or {}, base.get("pytest") or {}
    bad_head = set(hp.get("failed", []) + hp.get("errors", []))
    bad_base = set(bp.get("failed", []) + bp.get("errors", []))
    new = sorted(bad_head - bad_base)
    sc = head.get("selfcheck") or {}
    if sc.get("self_check") != "ok" or sc.get("available") is not True:
        return True, f"head self-check {sc.get('self_check')} available {sc.get('available')}"
    if new:
        return True, "new failures at head: " + ", ".join(new[:20])
    return False, f"head passed {hp.get('n_passed')} (base {bp.get('n_passed')}), no new failures"
