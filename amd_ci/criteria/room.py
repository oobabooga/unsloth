"""Studio's image engine on a card with little memory (diagnostic; judged by hand)."""
TITLE = "Studio native engine: decode whole when the card has room"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def _r(obs): return (obs.get("base") or {}).get("runs", [])
def gates(obs): return [("every load rendered every picture", len(_r(obs)) == 14 and all(r.get("ok") for r in _r(obs)), str([(r["arm"], r["model"], r["tag"], str(r.get("error", ""))[-200:]) for r in _r(obs) if not r.get("ok")])[:900])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(["| model | arm | card | tiles | decode s | picture s |", "|---|---|---|---|---|---|"] + [f"| {r['model']} | {r['arm']} | {r['tag']} | {[g['tile'] for g in r.get('gens', [])]} | {[g['decode'] for g in r.get('gens', [])]} | {[g['wall'] for g in r.get('gens', [])]} |" for r in _r(obs)])
