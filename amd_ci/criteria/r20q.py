#!/usr/bin/env python3
"""Criteria for probes/r20q_probe.py: arms valid, no LoRA = the base's clips, LoRAs attached and visible in the clip."""
TITLE = "LTX-2.5 GGUF with LoRAs on gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _runs(obs): return {x["arm"]: x for x in (obs.get("head") or {}).get("runs") or []}
def _f(x): return {c["name"]: c.get("frames") for c in (x or {}).get("clips") or []}


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); m, p, s, c = (q.get(k) or {} for k in "MPSC")
    lines = lambda x: " ".join(x.get("events") or [])
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("clips made", all(len(x.get("clips") or []) == 4 for x in (m, p, s, c)), str({k: [len(x.get("clips") or []), x.get("error")] for k, x in q.items()})[:500]),
            ("1632 layers", "1632 layer(s) beside the packed weights" in lines(s), ""), ("1248 layers", "1248 layer(s) beside the packed weights" in lines(c), "")]


def head_is_worse(base, head):
    q = _runs({"head": head}); m, p = _f(q.get("M")), _f(q.get("P"))
    if not m or m != p: return True, f"clips without a LoRA differ: {m} {p}"
    same = [k for a in "SC" for k, v in _f(q.get(a)).items() if v == m.get(k)]; return bool(same), f"clips a LoRA did not change: {same}" if same else "equal without a LoRA, changed by each LoRA"


def table(obs):
    out = ["| arm | load s | clip s | steps from first to last s | card peak GB | note |", "|---|---|---|---|---|---|"]
    for k, x in _runs(obs).items():
        cs = x.get("clips") or []; st = [round(c["steps_at"][-1] - c["steps_at"][0], 1) if len(c.get("steps_at") or []) > 1 else None for c in cs]
        out.append(f"| {k} | {[l['s'] for l in x.get('loads') or []]} | {[(c['name'], c['s']) for c in cs]} | {st} | {max([c['gpu_gb'] for c in cs] or [0])} | {(x.get('error') or '')[:200]} {x.get('main_lora') or ''} {x.get('plan_wrong') or ''} {x.get('load_wrong') or ''} |")
    return "\n".join(out)
