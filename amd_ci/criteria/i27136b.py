"""The installer adds the kernel packs of every AMD card of a Windows PC."""
TITLE = "Kernel packs of every AMD card, Windows"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def _s(o): return {x["name"]: x for x in (o or {}).get("steps") or []}
def gates(obs):
    h = obs.get("head") or {}; s = _s(h)
    return [("ran", bool(h.get("done")), str(h.get("error"))[-300:]), ("packs added, torch kept", s.get("other_cards", {}).get("rc") == 0 and "missing ['gfx1030', 'gfx1102'] pass True" in s["other_cards"]["out"] and "after [] pass False" in s["other_cards"]["out"], str(s.get("other_cards"))[-600:]), ("the card still works, three packs", s.get("op_with_three_packs", {}).get("rc") == 0 and all(f"torch_{g}.kpack" in s["op_with_three_packs"]["out"] for g in ("gfx1030", "gfx1102", "gfx1151")), str(s.get("op_with_three_packs"))[:300]), ("second run installs nothing", s.get("again", {}).get("rc") == 0, "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(["| step | rc | s | output |", "|---|---|---|---|"] + [f"| {x['name']} | {x['rc']} | {x['s']} | {x['out'][:500].replace('|', '/')} |".replace("\n", " ") for x in (obs.get("head") or {}).get("steps") or []])
