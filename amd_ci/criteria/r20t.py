#!/usr/bin/env python3
"""Criteria for probes/r20t_probe.py: main refuses the load with a LoRA, the change loads it, and its pictures are the ones of a LoRA switched on after the load."""
TITLE = "GGUF image models with a LoRA selected before the load, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]
SAME = [("later_a", "first_a"), ("later_b", "first_b"), ("later_two", "first_two"), ("later_a", "unloaded_a"), ("later_a", "offline_a"), ("later_a", "max_first"), ("other_later", "other_first"), ("low_later", "low_first"), ("plain_a", "first_plain"), ("plain_a", "after_wrong_plain"), ("later", "first")]


def _runs(obs): return {x["arm"]: x.get("steps") or {} for x in (obs.get("head") or {}).get("runs") or []}
def _px(s, n): return (s.get(n) or {}).get("px")


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); bad = "could not be applied"
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("base refuses the load", all(bad in ((q.get(k) or {}).get("load_lora") or {}).get("error", "") for k in ("ZM", "QM")), str({k: (q.get(k) or {}).get("load_lora") for k in ("ZM", "QM")})[:400])]


def head_is_worse(base, head):
    q = _runs({"head": head}); why = []
    for m, p, plain in (("ZM", "ZP", ("plain_a", "plain_b", "later_a", "later_b")), ("QM", "QP", ("plain", "later"))):
        M, P = q.get(m) or {}, q.get(p) or {}
        why += [f"{p} {n} differs from main" for n in plain if not _px(P, n) or _px(P, n) != _px(M, n)]
        why += [f"{p} {y} is not {x}" for x, y in SAME if (x in P or y in P) and (not _px(P, x) or _px(P, x) != _px(P, y))]
        why += [f"{p} LoRA changes nothing" for n, l in (("plain_a", "later_a"), ("plain", "later")) if n in P and _px(P, n) == _px(P, l)]
    return bool(why), "; ".join(why) or "loads with a LoRA, same pictures as with the LoRA switched on later, no change without a LoRA"


def table(obs):
    q = _runs(obs); names = []; [names.append(n) for s in q.values() for n in s if n not in names]; out = ["| step | " + " | ".join(q) + " |", "|---|" + "---|" * len(q)]
    cell = lambda v: "-" if v is None else (f"{v.get('s')} s " + (v.get("error", "")[:160] or v.get("px") or (f"plan {v['total_gb']} GB" if "total_gb" in v else "") or f"loaded={v.get('loaded')} {v.get('transformer_quant') or ''} {v.get('offload_policy') or ''}")).replace("|", "/")
    return "\n".join(out + [f"| {n} | " + " | ".join(cell(s.get(n)) for s in q.values()) + " |" for n in names])
