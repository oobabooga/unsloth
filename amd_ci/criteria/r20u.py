#!/usr/bin/env python3
"""Criteria for probes/r20u_probe.py: main refuses a ControlNet on a GGUF, the change takes it, and a picture without it is unchanged."""
TITLE = "ControlNet beside a GGUF image model, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _runs(obs): return {x["arm"]: x.get("steps") or {} for x in (obs.get("head") or {}).get("runs") or []}
def _px(s, n): return (s.get(n) or {}).get("px")


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); m = (q.get("EM") or q.get("QM") or {}).get("control_a") or {}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("base refuses the control", "ControlNet is not supported" in m.get("error", ""), str(m)[:300])]


def head_is_worse(base, head):
    q = _runs({"head": head}); M, G = q.get("EM") or q.get("QM") or {}, q.get("EG") or q.get("QG") or {}; why = []
    if "EG" in q: G = {**G, "control_a": G.get("control_e")}
    if not _px(G, "plain_a") or _px(G, "plain_a") != _px(M, "plain_a"): why.append("a picture without a ControlNet differs from main")
    if not _px(G, "control_a") or _px(G, "control_a") == _px(G, "plain_a"): why.append("the control changes nothing")
    why += [f"{a} is not {b}" for a, b in (() if "EG" in q else (("control_zero", "plain_a"), ("plain_again", "plain_a"), ("control_again", "control_a"))) if _px(G, a) != _px(G, b)]
    return bool(why), "; ".join(why) or "the GGUF takes the control, repeats it, and is unchanged without it"


def table(obs):
    q = _runs(obs); names = []; [names.append(n) for s in q.values() for n in s if n not in names]; out = ["| step | " + " | ".join(q) + " |", "|---|" + "---|" * len(q)]
    cell = lambda v: "-" if v is None else (f"{v.get('s')} s, peak {v.get('gpu_gb')} GB " + (v.get("error", "")[:160] or v.get("px") or f"loaded={v.get('loaded')} {v.get('transformer_quant') or ''} {v.get('dtype') or ''} {v.get('offload_policy') or ''}")).replace("|", "/")
    return "\n".join(out + [f"| {n} | " + " | ".join(cell(s.get(n)) for s in q.values()) + " |" for n in names])
