#!/usr/bin/env python3
"""Criteria for probes/r21n_probe.py: the arms are valid and the change takes INT8 attention with a LoRA; the bar itself is on top of handoff_dec23c/r21n.md."""
TITLE = "MiniMax-H3 video with a LoRA on gfx1151: INT8 attention under Auto, base (M) against head (P)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _runs(h): return {x["arm"]: x for x in (h or {}).get("runs") or []}


def gates(obs):
    h = obs.get("head") or {}; q = _runs(h); w = (q.get("P2") or {}).get("load") or {}
    return [("trees differ", h.get("trees") == {"head": False, "base": True}, str(h.get("trees"))), ("INT8 attention with a LoRA", w.get("int8_attention") is True, str(w)[:300]),
            ("two pairs or more", len(h.get("timing") or []) >= 2, str({k: [len(x["clips"]), x.get("error")] for k, x in q.items()})[:500])]


def head_is_worse(base, head):
    t = [x["step_time_20_steps"] for x in head.get("timing") or []]; s = (head.get("score") or {}).get("metrics") or {}; bad = [k for k, v in s.items() if v and not v["pass"]]
    return (not t or max(t) > 1.0 or bool(bad)), f"step time {t}, distance {s}"


def table(obs):
    h = obs.get("head") or {}; L = ["| arm | load s | INT8 attention | clip, seconds, first 2 steps, later steps | error |", "|---|---|---|---|---|"]
    return "\n".join(L + [f"| {k} | {(x.get('load') or {}).get('s')} | {(x.get('load') or {}).get('int8_attention')} | {[(c['name'], c['seed'], c['s'], c.get('exact_step_s'), c.get('later_step_s')) for c in x['clips']]} | {(x.get('error') or '')[:200]} |" for k, x in _runs(h).items()] + ["", str(h.get("timing")), str((h.get("score") or {}).get("metrics"))])
