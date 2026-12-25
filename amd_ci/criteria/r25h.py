#!/usr/bin/env python3
"""Criteria for probes/r25h_probe.py: on base the first forward of a new size ends with SpeculationLogDivergence, on head every forward runs compiled."""
TITLE = "gfx1151 Linux: first compiled clip of a two-expert Wan DiT with flash attention on Auto"
MODE = "differential"
NEEDS = ["gpu", "rocm"]
def _arms(o): return (o or {}).get("arms") or {}
def _errors(o): return [f"{k} {c['call']} {c['size']}: {c['error'][:120]}" for k, x in _arms(o).items() for c in x.get("calls") or [] if c.get("error")]
def gates(obs):
    out = []
    for n in ("base", "head"):
        x = _arms(obs.get(n))
        out.append((f"{n}: arms ran", bool(x) and not any(v.get("error") for v in x.values()), str({k: v.get("error", "")[-300:] for k, v in x.items()})))
        out.append((f"{n}: flash on Auto, blocks compiled", all("flash" in (v.get("engaged") or []) and all("compiled" in s for s in v.get("speed") or [[]]) for v in x.values()), str({k: (v.get("engaged"), v.get("speed")) for k, v in x.items()})[:600]))
        out.append((f"{n}: own tree", all(f"/{n}/" in str(v.get("file")) for v in x.values()), str([v.get("file") for v in x.values()])[:300]))
    return out
def base_shows_defect(base, *_):
    e = [x for x in _errors(base) if "SpeculationLog" in x]
    return bool(e), "; ".join(e) or "every forward ran"
def head_is_fixed(head, *_):
    e = _errors(head) + [f"{k}: eager fallback {x['fallback']}" for k, x in _arms(head).items() if x.get("fallback")]
    e += [f"{k} {c['call']} {c['size']}: not finite" for k, x in _arms(head).items() for c in x.get("calls") or [] if c.get("finite") is False]
    return not e, "; ".join(e) or "every forward ran compiled"
def table(obs):
    rows = ["| state | arm | call | size | s | restarts | rel L1 to eager | result |", "|---|---|---|---|---|---|---|---|"]
    for n in ("base", "head"):
        for k, x in _arms(obs.get(n)).items():
            for c in x.get("calls") or []: rows.append(f"| {n} | {k} | {c['call']} | {c['size']} | {c['s']} | {c['n_restart']} | {c.get('rel_l1_eager', '')} | {str(c.get('error') or 'ok')[:140].replace('|', '/')} |".replace("\n", " "))
            rows.append(f"| {n} | {k} | graphs {x.get('graphs')} | | | | | {str(x.get('verdicts'))[:900]} |")
    return "\n".join(rows)
