"""A folder named like the original: with a LoRA merged into its weights it must draw other pictures than the original, a plain copy the same ones as before."""
TITLE = "A fine-tuned FLUX.2 klein 4B folder that keeps the original's name, gfx1151"
MODE = "regression"
NEEDS = []
def _p(o): return (o or {}).get("pictures") or {}
def _s(o, k): return _p(o).get(k, {}).get("sha")
def gates(obs):
    out = []
    for s in ("base", "head"): o = obs.get(s) or {}; out.append((f"{s}: ran to the end without an error", bool(o.get("done")) and not o.get("error") and not o.get("errors"), str(o.get("error") or o.get("errors"))[-800:]))
    b = obs.get("base"); out.append(("main draws the original's pictures for the fine-tune", all(_s(b, f"own_int8_p{i}") and _s(b, f"own_int8_p{i}") == _s(b, f"copy_int8_p{i}") for i in (0, 1)), str({k: x["sha"] for k, x in _p(b).items()}))); return out
def head_is_worse(base, head):
    bad = [f"{q}_p{i}: still the original's" for q in ("own_int8", "own_auto") for i in (0, 1) if not _s(head, f"{q}_p{i}") or _s(head, f"{q}_p{i}") == _s(head, f"copy_{q[4:]}_p{i}")]
    bad += [f"{k}: a copy changed" for k in _p(base) if k.startswith(("hub_", "copy_")) and _s(base, k) != _s(head, k)]
    return bool(bad), "; ".join(bad)[:1200] or "the fine-tune draws with its own weights, the copy draws the same bytes as before"
def table(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}; rows = ["| picture | main | change |", "|---|---|---|"]
    for k in dict.fromkeys([*_p(b), *_p(h)]): rows.append(f"| {k} | {_p(b).get(k)} | {_p(h).get(k)} |")
    for k in dict.fromkeys([*(b.get("loads") or {}), *(h.get("loads") or {})]): rows.append(f"| load {k} | {(b.get('loads') or {}).get(k)} | {(h.get('loads') or {}).get(k)} |")
    return "\n".join(rows + [f"| check | - | {h.get('check_copy')} {h.get('check_own')} |"])
