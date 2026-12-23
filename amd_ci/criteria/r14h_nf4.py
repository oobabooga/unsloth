#!/usr/bin/env python3
"""Criteria for probes/r14h_nf4_probe.py: base cannot load Ideogram 4 nf4 (its split q/k/v stay empty), head loads and renders it."""
TITLE = "Ideogram 4 nf4 through Studio: load and two renders, base against head"
MODE = "differential"
NEEDS = ["gpu", "rocm", "nvidia", "discrete_gpu"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for n, o in _states(obs).items():
        out += [(f"{n}: a ROCm GPU", bool(o.get("gpu")) and o.get("hip") not in (None, "None"), str(o.get("gpu"))),
                (f"{n}: bitsandbytes 4-bit works here", o.get("bnb_rc") == 0 and "BNB" in str(o.get("bnb")), str(o.get("bnb"))[-300:]),
                (f"{n}: weights downloaded", o.get("fetch_rc") == 0, str(o.get("fetch"))[-200:]),
                (f"{n}: the server answered a load", o.get("load") in ("ok", "error"), str(o.get("load") or o.get("error")))]
    return out


def base_shows_defect(base):
    return base.get("load") == "error" and "meta tensor" in str(base.get("load_error"))


def head_is_fixed(head):
    rs = [head.get(f"render{i}") or {} for i in (1, 2)]
    return head.get("load") == "ok" and all(min(x.get("std") or [0]) > 5 for x in rs)


def table(obs):
    rows = ["| state | load | seconds | render 1 | render 2 |", "|---|---|---|---|---|"]
    for n, o in _states(obs).items():
        rows.append(f"| {n} | {o.get('load')} {str(o.get('load_error') or '')[:120]} | {o.get('load_s')} | {o.get('render1')} | {o.get('render2')} |")
    return "\n".join(rows)
