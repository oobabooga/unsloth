#!/usr/bin/env python3
"""Criteria for probes/r38f_probe.py: a published component file draws the picture of the same file with corrected names; before it was refused."""
TITLE = "Published VAE and text encoder files, gfx1151"
MODE = "regression"
NEEDS = []
C = ("krea", "klein", "moss")
def _p(o): return (o or {}).get("pictures") or {}
def _s(p, k): return (p.get(k) or {}).get("sha")
def gates(obs):
    b, h = _p(obs.get("base")), _p(obs.get("head"))
    return [("corrected names draw on both", all(_s(x, f"{c}_names_fixed") for x in (b, h) for c in C), str((obs.get("base") or {}).get("error"))[-300:] + str((obs.get("head") or {}).get("error"))[-300:]),
            ("both draw the same with corrected names", all(_s(b, f"{c}_names_fixed") == _s(h, f"{c}_names_fixed") for c in C), ""),
            ("base refuses the published files", all((b.get(f"{c}_published") or {}).get("refused") for c in C), str([(b.get(f"{c}_published") or {}).get("refused") for c in C])[:500])]
def head_is_worse(base, head):
    h = _p(head); ok = all(_s(h, f"{c}_published") is not None and _s(h, f"{c}_published") == _s(h, f"{c}_names_fixed") for c in C)
    return not ok, "the published files draw the pictures of the same files with corrected names" if ok else str({k: (_s(h, k), (h[k] or {}).get("refused")) for k in h})[:900]
def table(obs):
    k = ("size", "load_s", "s", "quant", "te", "vae_dtype", "sha", "vs_krea_own_encoder", "vs_klein_own_vae", "vs_moss_own_encoder", "refused")
    return "\n".join(["| state | picture | " + " | ".join(k) + " |", "|---" * (len(k) + 2) + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c))[:260].replace("|", "/").replace("\n", " ") for c in k) + " |" for s in ("base", "head") for n, x in _p(obs.get(s)).items()])
