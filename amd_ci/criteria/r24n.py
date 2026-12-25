#!/usr/bin/env python3
"""Criteria for probes/r24n_probe.py: every arm ran, no LoRA = the base's clips, a LoRA changes the clip and is held beside the packed weights."""
TITLE = "Wan 2.2 GGUF with LoRAs on gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _runs(obs): return {x["arm"]: x for x in (obs.get("head") or {}).get("runs") or []}
def _f(x): return {c["name"]: c.get("frames") for c in (x or {}).get("clips") or []}


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs)
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("the probe ended by itself", bool(q) and not h.get("error") and "min" in h, str(h.get("error"))),
            ("every arm ran", bool(q) and not [k for k, x in q.items() if x.get("error")], str({k: x["error"][:200] for k, x in q.items() if x.get("error")})),
            ("LoRA beside the packed weights", all((l.get("status") or {}).get("lora_fuse") == "side_branch" for k, x in q.items() if k[:2] in ("5S", "AS") for l in x["loads"]), "")]


def head_is_worse(base, head):
    q = _runs({"head": head}); bad = []; seen = 0
    for m in "5A":
        for n in ("", "4"):
            base_clips = [_f(q[k]) for k in q if k.startswith(m + "M") and (k == m + "M4") == bool(n)]; plain = [_f(q[k]) for k in q if k.startswith(m + "P") and (k == m + "P4") == bool(n)]
            for f in plain:
                for name, v in f.items():
                    if base_clips: seen += 1; bad += [] if v and v in [b.get(name) for b in base_clips] else [f"{m}P{n} {name} differs from every start of the base"]
        for k in q:
            if k.startswith(m + "S") and k != m + "SD": bad += [f"{k} {name}: the LoRA changed nothing" for name, v in _f(q[k]).items() if v in [_f(q[j]).get(name) for j in q if j[:2] in (m + "M", m + "P")]]
    if "5C" in q and "5B" in q:
        m, h = _f(q["5C"]), _f(q["5B"]); seen += 1
        if not m.get("warm") or m["warm"] != m.get("warm2"): bad.append("VOID: the base's own two warm clips differ")
        if h.get("after_stop") != h.get("again"): bad.append("5B: the clip after a Stop differs from its repeat")
        if h.get("removed") != m.get("warm"): bad.append("5B: the clip after the LoRA was taken out differs from the base's")
    return bool(bad), "; ".join(bad) or f"{seen} clips without a LoRA equal the base's"


def table(obs):
    out = ["| arm | load s | clip s | steps from first to last s | card peak GB | note |", "|---|---|---|---|---|---|"]
    for k, x in _runs(obs).items():
        cs = [c for c in x.get("clips") or [] if "s" in c]; st = [round(c["steps_at"][-1] - c["steps_at"][0], 1) if len(c.get("steps_at") or []) > 1 else None for c in cs]
        out.append(f"| {k} | {[l.get('s') for l in x.get('loads') or []]} | {[(c['name'], c['s'], c.get('frames')) for c in cs]} | {st} | {max([c['gpu_gb'] for c in cs] or [0])} | {(x.get('error') or '')[:200]} {x.get('main_lora') or ''} {x.get('wrong_lora_plan') or ''} {x.get('wrong_lora_load') or ''} |")
    return "\n".join(out)
