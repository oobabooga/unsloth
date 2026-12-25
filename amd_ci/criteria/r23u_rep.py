#!/usr/bin/env python3
"""Criteria for probes/r23u_rep_probe.py: a measurement."""
TITLE = "Copies from and to ordinary memory whose pages changed, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _h(obs): return obs.get("head") or {}
def gates(obs): return [("part 1 ran", bool(_h(obs).get("holes")) and all(x["rc"] == 0 for x in _h(obs)["holes"]), str([x["tail"] for x in _h(obs).get("holes") or [] if x["rc"]])[:600])]
def head_is_worse(base, head): return False, "measurement"
def table(obs):
    L = ["| arm | MiB | step | when | control changed | copies to the GPU, wrong | copies to RAM, wrong |", "|" + "---|" * 7]
    L += [f"| {x['arm']} | {m['mib']} | {m['step']} | {m['when']} | {m['control_changed']} of {m['control']} | {m['up_wrong']} of {m['up']} | {m['down_wrong']} of {m['down']} |" for x in _h(obs).get("holes") or [] for m in x["modes"]]
    return "\n".join(L + ["", *(f"- trial {t['n']} {t['arm']}: {[[x['arm'], x['low'], len(x['bad'])] for x in t['rounds']]} {'released' if t['released'] else ''}" for t in _h(obs).get("trials") or [])])
