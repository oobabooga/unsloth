def trials(o): return (o or {}).get("trials") or []
def wedged(t): return t["rc"] == "stuck" and (t["embedder_silent_s"] or 0) > max(60, 10 * (t["slowest_encode_s"] or 0))
def stuck(o): return sum(wedged(t) for t in trials(o))
def clean(o): return bool(trials(o)) and all(t["rc"] == 0 and t["executed"] == o["calls"] == t["approved"] and t["soak"] and t["soak"]["encodes"] > 0 for t in trials(o))
def line(o): return "; ".join(f"rc={t['rc']} approved={t['approved']} executed={t['executed']} max_wait={t['max_wait_s']}s embedder_silent={t['embedder_silent_s']}s slowest_encode={t['slowest_encode_s']}s soak={t['soak']}" for t in trials(o)) or "no trials"
def gates(obs):
    out = []
    for n in ("base", "head"):
        ok = [t for t in trials(obs.get(n)) if t.get("setup")]
        s = ok[0]["setup"] if ok else {}
        out.append((f"{n}: real embedder loaded on ROCm torch, archive on", bool(ok) and len(ok) == len(trials(obs.get(n))) and bool(s.get("hip")) and s.get("archive") is True, str(s)))
        crashed = [t["err"][-300:] for t in trials(obs.get(n)) if t["rc"] not in (0, "stuck")]
        out.append((f"{n}: no trial crashed", not crashed, "; ".join(crashed) or "ok"))
    return out
def table(obs):
    return "\n".join(["| state | trials |", "|---|---|"] + [f"| {n} | {line(o)} |" for n, o in obs.items()])
