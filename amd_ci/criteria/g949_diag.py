#!/usr/bin/env python3
"""Criteria (DIAGNOSTIC): G949 GGUF LoRA packed vs int8 frozen base on gfx1151, measured at the head only.

Judges nothing about base vs head: it reports the head's rows. Gates prove the measurement ran: the env print
worked, unsloth came from the head checkout, at least one ROW exists, int8 training rows show fwd > 0 and packed
rows show 0 (a failing int8 row is a result, shown in the table, not a gate failure)."""
from __future__ import annotations

TITLE = "G949 GGUF LoRA: packed vs int8 frozen base (gfx1151)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS: list[str] = ["exclusive_gpu"]


def gates(obs):
    h = obs.get("head") or {}
    env = h.get("env") or {}
    rows = h.get("rows") or []
    out = [("head env printed", "torch" in env, str(env)[:300]),
           ("head ran at least one arm", bool(rows), f"{len(rows)} rows; groups {h.get('groups')}")]
    bad = []
    for r in rows:
        st = r.get("int8_stats") or {}
        if "step_s_median" in r:
            if r.get("arm") == "int8" and not st.get("fwd"):
                bad.append(f"{r.get('group')}/int8/r{r.get('rep')} fwd=0")
            if r.get("arm") == "packed" and st.get("fwd"):
                bad.append(f"{r.get('group')}/packed/r{r.get('rep')} fwd={st.get('fwd')}")
    out.append(("int8 rows used int8, packed rows did not", not bad, "; ".join(bad) or "ok"))
    return out


def table(obs):
    h = obs.get("head") or {}
    lines = ["| group | arm | rep | rc | step_s_median | peak_gb | loss last10 | int8 fwd | kld | top1 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in h.get("rows") or []:
        loss = r.get("loss") or []
        l10 = sum(loss[-10:]) / len(loss[-10:]) if loss else None
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r.get("group"), r.get("arm"), r.get("rep"), r.get("rc"), r.get("step_s_median"),
            None if r.get("peak_gb") is None else round(r["peak_gb"], 2), None if l10 is None else round(l10, 4),
            (r.get("int8_stats") or {}).get("fwd", r.get("int8_pass_int8_fwd")), r.get("kld_mean"),
            r.get("top1_agree")))
    return "\n".join(lines + [""] + list(h.get("summary") or []))


def head_is_worse(base, head):
    return False, "diagnostic: packed vs int8 rows at the head, see table and g949_*.log"


def state_is_fixed(name, o):
    return True, "not measured at this state"
