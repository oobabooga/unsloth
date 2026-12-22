#!/usr/bin/env python3
"""Criteria: Studio GRPO rewards the right answer for QA-style answer columns, and nothing else moves.

Defect: the known correct completion scores below 1 on list / number / TriviaQA / SQuAD answers.
Controls that must hold at every state: plain and message answers score 1, every run completes with finite
losses and a saved adapter on the gfx1151 GPU, and the SFT responses-only losses match the base."""

from __future__ import annotations

import math

TITLE = "Studio GRPO answer columns and SFT responses only, real training on gfx1151"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia"]
CONTROLS, FIXED = ("plain", "messages"), ("list", "numbers", "trivia", "squad")
STEPS = {"sft": 5}
_BASE_SFT: list = []


def _cases(o: dict) -> dict:
    return (o or {}).get("cases") or {}


def gold(c: dict):
    g = c.get("gold") or []
    return sum(g) / len(g) if g else None


def ran(name: str, c: dict) -> list[str]:
    out = []
    if c.get("error"):
        out.append(f"{name}: {str(c['error']).strip().splitlines()[-1][:200]}")
    if not c.get("complete"):
        out.append(f"{name}: did not complete")
    steps = {s: v for s, v in c.get("losses") or []}
    if len(steps) < STEPS.get(name, 3) or not all(math.isfinite(v) for v in steps.values()):
        out.append(f"{name}: losses {c.get('losses')}")
    if not c.get("adapter_bytes"):
        out.append(f"{name}: no adapter saved")
    if not c.get("hip") or "gfx1151" not in str(c.get("arch")) or not (c.get("peak_mib") or 0) > 50:
        out.append(f"{name}: not on the gfx1151 GPU (hip {c.get('hip')}, {c.get('arch')}, peak {c.get('peak_mib')} MiB)")
    if c.get("bf16") is not True:
        out.append(f"{name}: bf16 unsupported")
    return out


def health(o: dict) -> list[str]:
    cs = _cases(o)
    out = [p for n in (*CONTROLS, *FIXED, "sft") for p in ran(n, cs.get(n) or {})]
    return out + [f"{n}: gold reward {gold(cs.get(n) or {})}" for n in CONTROLS if gold(cs.get(n) or {}) != 1.0]


def sft(o: dict) -> list[float]:
    return [v for _, v in sorted((_cases(o).get("sft") or {}).get("losses") or [])]


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    base = obs.get("base") or {}
    _BASE_SFT[:] = sft(base)
    p = health(base)
    return [("base: every run trained on the GPU and the plain / message controls score 1", not p, "; ".join(p) or "ok")]


def table(obs: dict) -> str:
    rows = ["| state | case | answer delivered | correct completion scores | losses | peak MiB |", "|---|---|---|---|---|---|"]
    for s in ("base", "head", "merge"):
        for n, c in _cases(obs.get(s)).items():
            rows.append(f"| {s} | {n} | {', '.join(c.get('answers') or []) or '-'} | {gold(c)} | "
                        f"{[round(v, 4) for _, v in c.get('losses') or []]} | {c.get('peak_mib')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return all((gold(_cases(base).get(n) or {}) or 0) < 1.0 for n in FIXED)


def problems(o: dict) -> list[str]:
    out = health(o) + [f"{n}: gold reward {gold(_cases(o).get(n) or {})}" for n in FIXED if gold(_cases(o).get(n) or {}) != 1.0]
    s = sft(o)
    if len(s) != len(_BASE_SFT) or any(abs(a - b) > 0.05 * max(abs(b), 0.1) for a, b in zip(s, _BASE_SFT)):
        out.append(f"sft losses {s} vs base {_BASE_SFT}")
    return out


def head_is_fixed(head: dict):
    p = problems(head)
    return (not p, "; ".join(p))
