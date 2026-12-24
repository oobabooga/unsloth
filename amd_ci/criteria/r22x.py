#!/usr/bin/env python3
"""Criteria for probes/r22x_probe.py: with a LoRA the change launches fewer rotation kernels than main and gives the same picture; strength 0 = a load without a LoRA."""
TITLE = "FLUX.3 klein in INT8 with a LoRA shares one rotation per block, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _runs(obs): return {x["arm"]: x.get("steps") or {} for x in (obs.get("head") or {}).get("runs") or []}
def _px(s, n): return (s.get(n) or {}).get("px")
def _rot(s, n): return sum(v for k, v in ((s.get(n) or {}).get("n") or {}).items() if "rotq" in k or "h16" in k)


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); b = q.get("kB1") or {}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("rotations counted on main", _rot(b, "on_a1") > 0, str(_rot(b, "on_a1"))), ("main launches more with a LoRA", _rot(b, "on_a1") > _rot(b, "plain_a1") > 0, f"{_rot(b, 'on_a1')} / {_rot(b, 'plain_a1')}")]


def head_is_worse(base, head):
    q = _runs({"head": head}); H, B = q.get("kH1") or {}, q.get("kB1") or {}; why = [f"{a} {n}: {v['error'][:200]}" for a, s in q.items() for n, v in s.items() if v.get("error")]
    why += [f"{n} differs from main" for n in ("on_a1", "on_b", "on04_a", "back_a", "plain_a1", "plain_b") if not _px(H, n) or _px(H, n) != _px(B, n)]
    why += [f"{n}: strength 0 is not the load without a LoRA" for n, m in (("off_a1", "plain_a1"), ("off_b", "plain_b")) if _px(H, n) != _px(H, m)]
    if not _rot(H, "on_a1") < _rot(B, "on_a1"): why.append("no fewer rotations")
    return bool(why), "; ".join(why) or "fewer rotations, same pictures as main"


def table(obs):
    q = _runs(obs); names = []; [names.append(n) for s in q.values() for n in s if n not in names]; out = ["| step | " + " | ".join(q) + " |", "|---|" + "---|" * len(q)]
    cell = lambda v: "-" if v is None else (v.get("error", "")[:120] or (f"{v['gen_s']} s {v['px'][:8]} {v['n']}" if "px" in v else f"{v.get('s')} s {v.get('transformer_quant')}")).replace("|", "/")
    return "\n".join(out + [f"| {n} | " + " | ".join(cell(s.get(n)) for s in q.values()) + " |" for n in names])
