#!/usr/bin/env python3
"""Rows equal the package's output bit for bit, gradients keep one launch, guided pictures do not change."""
TITLE = "flash_attn one row per launch: outputs, gradients, guided pictures (gfx1151)"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _h(obs): return obs.get("head") or {}
def gates(obs): return [("probe ran", bool(_h(obs).get("cases")), "")]
def _px(run): return {x["name"]: x["px"] for x in run.get("pics") or []}
def head_is_worse(base, head):
    why = [str(c) for c in head.get("cases") or [] if not c["ok"]] + ([] if head.get("done") else ["cases not finished"])
    runs = head.get("runs") or []
    if len(runs) != 2 or not all(x.get("done") for x in runs): why.append("pictures not finished: " + str([x.get("error") for x in runs])[-600:])
    else:
        on, off = map(_px, runs)
        if on != off: why.append(f"pictures differ on/off: {on} {off}")
    return bool(why), "; ".join(why)[:3000] or "all equal"
def table(obs):
    h = _h(obs); rows = ["| batch, q, kv, heads, dim, grad | launches before | after | ok |", "|---|---|---|---|"] + [f"| {c['case']} | {c['before']} | {c['launches']} | {c['ok']} |" for c in h.get("cases") or []]
    rows += ["", "| arm | picture | n | s per picture | px | flash calls (batch, tokens) |", "|---|---|---|---|---|---|"]
    return "\n".join(rows + [f"| {x.get('arm')} | {k['name']} | {k['n']} | {k['per_picture_s']} | {k['px']} | {k.get('flash_calls')} |" for x in h.get("runs") or [] for k in x.get("pics") or []])
