#!/usr/bin/env python3
"""Criteria for probes/r39d_probe.py: under group offload a LoRA or an unload ends the running compile within 3 s, no streamed block stays on the card, and every picture with the LoRA is the one of an Eager load."""
TITLE = "A LoRA or an unload during the compile under group offload, gfx1151"
MODE = "regression"
NEEDS = []
U = ("streamed", "tier24")
def _p(o): return (o or {}).get("pictures") or {}
def _sha(p, k): return (p.get(k) or {}).get("sha")
def _stops(o, u): return {k: x for k, x in _p(o).items() if k.startswith(f"{u}_lora_") and x.get("wait") is not None}
def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}; first = "streamed_lora_2.0s"
    return [("no error", not (b.get("error") or h.get("error")), str([b.get("error"), h.get("error")])[-600:]),
            ("the blocks are streamed", all((o.get("loads") or {}).get("streamed_auto", {}).get("offload") == "group" and o["loads"]["streamed_auto"]["streamed"] > 0 for o in (b, h)), str([(o.get("loads") or {}).get("streamed_auto") for o in (b, h)])[:500]),
            ("a compile was running on both when the LoRA came", all((_p(o).get(first) or {}).get("wait") is not None for o in (b, h)), str([_p(o).get(first) for o in (b, h)])[:500]),
            ("both draw the same with Eager", _sha(_p(b), "streamed_eager_lora") == _sha(_p(h), "streamed_eager_lora") is not None, "")]
def head_is_worse(base, head):
    bad = []; h = _p(head)
    for u in U:
        for k, x in _stops(head, u).items():
            if x["wait"] > 3: bad.append(f"{k} waited {x['wait']} s")
            if x.get("left_on_card"): bad.append(f"{k}: {x['left_on_card']} MiB of streamed blocks stayed on the card")
        for k, x in h.items():
            if k.startswith(f"{u}_lora_") and x.get("sha") != _sha(h, f"{u}_eager_lora"): bad.append(f"{k}: not the Eager load's picture")
        if _sha(h, f"{u}_compiled_2") != _sha(_p(base), f"{u}_compiled_2"): bad.append(f"{u}: the compiled picture differs from the base's")
        x = ((head or {}).get("unload") or {}).get(u) or {}
        if x.get("compiling") and x.get("s", 99) > 3: bad.append(f"{u}: unload took {x['s']} s")
    return bool(bad), "; ".join(bad) or "each stop within 3 s, nothing left on the card, the pictures are the Eager load's"
def table(obs):
    k = ("s", "sha", "compiled", "bg", "wait", "bg_after", "left_on_card", "refused"); q = ("s", "offload", "streamed", "resident", "dtype", "speed")
    rows = ["| state | load | " + " | ".join(q) + " |", "|---" * (len(q) + 2) + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c)) for c in q) + " |" for s in ("base", "head") for n, x in ((obs.get(s) or {}).get("loads") or {}).items()]
    rows += ["", "| state | picture | " + " | ".join(k) + " |", "|---" * (len(k) + 2) + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c))[:300].replace("|", "/").replace("\n", " ") for c in k) + " |" for s in ("base", "head") for n, x in _p(obs.get(s)).items()]
    return "\n".join(rows + [""] + [f"{s}: unload {(obs.get(s) or {}).get('unload')}, env {(obs.get(s) or {}).get('env')}, {(obs.get(s) or {}).get('min')} min" for s in ("base", "head")])
