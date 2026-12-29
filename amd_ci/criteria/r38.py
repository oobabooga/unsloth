#!/usr/bin/env python3
"""Criteria for probes/r38_probe.py: Chroma draws the published LoRA like the same LoRA in diffusers' names; before it was refused."""
TITLE = "Chroma1-HD with a published LoRA in original layer names, gfx1151"
MODE = "regression"
NEEDS = []
def _p(o): return (o or {}).get("pictures") or {}
def _s(p, k): return (p.get(k) or {}).get("sha")
def gates(obs):
    b, h = _p(obs.get("base")), _p(obs.get("head"))
    return [("all pictures on both", all(_s(x, k) for x in (b, h) for k in ("none", "other_names")), str((obs.get("base") or {}).get("error"))[-300:] + str((obs.get("head") or {}).get("error"))[-300:]),
            ("base refuses the published file", bool((b.get("published") or {}).get("refused")), str((b.get("published") or {}).get("refused"))[:300]),
            ("both draw the same without a LoRA", _s(b, "none") is not None and _s(b, "none") == _s(h, "none"), f"{_s(b, 'none')} {_s(h, 'none')}"),
            ("the LoRA changes the picture", _s(b, "none") != _s(b, "other_names"), "")]
def head_is_worse(base, head):
    b, h = _p(base), _p(head); ok = _s(h, "published") is not None and _s(h, "published") == _s(h, "other_names") == _s(b, "other_names") and _s(h, "published_strength_0") == _s(h, "none")
    return not ok, "the published file draws the picture of the same LoRA in diffusers' names, strength 0 the one without a LoRA" if ok else str({k: _s(h, k) for k in h})[:900]
def table(obs):
    k = ("size", "steps", "s", "sha", "lora_layers", "vs_other_names", "refused")
    return "\n".join(["| state | picture | " + " | ".join(k) + " |", "|---" * (len(k) + 2) + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c))[:300].replace("|", "/").replace("\n", " ") for c in k) + " |" for s in ("base", "head") for n, x in _p(obs.get(s)).items()])
