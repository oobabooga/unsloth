"""An AMD PC whose PyTorch has kernels for another card only: base against head on Windows."""
TITLE = "Pictures on a Radeon without PyTorch kernels, Windows"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def _s(o): return {x["name"]: x for x in (o or {}).get("steps") or []}
def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    return [("both ran", bool(b.get("done") and h.get("done")), f"{b.get('error')} | {h.get('error')}"[-500:]), ("the card works with its own pack", _s(b).get("op_own_pack", {}).get("rc") == 0, str(_s(b).get("op_own_pack"))[:200])]
def base_shows_defect(b): s = _s(b); return bool(s.get("op_other_pack", {}).get("rc")) and s.get("picture", {}).get("server_exit") not in (None, 0), str({k: s.get(k) for k in ("op_other_pack", "picture")})[:500]
def head_is_fixed(h): s = _s(h); return s.get("picture", {}).get("server_exit") is None and "cannot run the PyTorch build" in str(s.get("picture", {}).get("error")), str(s.get("picture"))[:500]
def table(obs):
    o = ["| state | step | s | rc / server exit | result |", "|---|---|---|---|---|"]
    for k in ("base", "head"): o += [f"| {k} | {x['name']} | {x.get('s')} | {x.get('rc', x.get('server_exit'))} | {str(x.get('error') or x.get('out') or '')[:260].replace('|', '/')} |".replace("\n", " ") for x in (obs.get(k) or {}).get("steps") or []]
    return "\n".join(o)
