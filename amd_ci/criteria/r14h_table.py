#!/usr/bin/env python3
"""Criteria for probes/r14h_table_probe.py: base draws the grey refusal card for a harmless caption, head a picture."""
TITLE = "Ideogram 4 nf4-diffusers through Studio: five captions, base against head"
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


def _kyoto(o):
    return min((o.get("render0") or {}).get("std") or [0])


def base_shows_defect(base):
    return base.get("load") == "ok" and 0 < _kyoto(base) < 25


def head_is_fixed(head):
    return head.get("load") == "ok" and _kyoto(head) > 25


def table(obs):
    ks = (0, 2, 5, 7, 1)
    rows = ["| state | load | " + " | ".join(f"caption {k}" for k in ks) + " |", "|---" * (len(ks) + 2) + "|"]
    for n, o in _states(obs).items():
        rows.append(f"| {n} | {o.get('load')} {o.get('status')} | " + " | ".join(str(o.get(f"render{k}")) for k in ks) + " |")
    return "\n".join(rows)
