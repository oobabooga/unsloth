#!/usr/bin/env python3
"""Criteria for probes/r22k_probe.py: a refused convolution workspace, stock against pieces; numbers are judged by hand."""
TITLE = "A refused convolution workspace on a Radeon GPU, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _h(obs): return (obs.get("head") or {}).get("runs") or {}
def gates(obs):
    d = _h(obs).get("decode") or {}
    return [("the request is refused without pieces", (d.get("stock") or {}).get("ooms", 0) > 0, str(d.get("stock"))[:400]),
            ("pieces ran", ((d.get("pieces") or {}).get("counts") or {}).get("pieces", 0) > 0, str(d.get("pieces"))[:400])]
def head_is_worse(base, head):
    why = [f"{k}: {v['error'][:500]}" for k, v in (head.get("runs") or {}).items() if v.get("error")]
    return bool(why), "; ".join(why)[:1500] or "every step ran"
def table(obs):
    import json
    return "\n".join(f"- {k} {a}: {json.dumps(b)[:900]}" for k, v in _h(obs).items() for a, b in v.items())
