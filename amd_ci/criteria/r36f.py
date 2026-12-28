"""Is an LTX-2.5 clip of the released engine a picture on this Radeon?"""
TITLE = "LTX-2.5 clip on a Radeon"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; c = b.get("cells") or []
    return [("ran", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-400:]), ("Radeon used", any(x.get("device") for x in c), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    b = obs.get("base") or {}; o = ["```"] + [str(x)[:400] for x in b.get("sum", [])] + ["```", "", "| cell | device | rc | s | frames | mean | spread | loud | broken |", "|---|---|---|---|---|---|---|---|---|"]
    return "\n".join(o + [f"| {c['name']} | {c.get('device')} | {c.get('rc')} | {c.get('s')} | {c.get('frames')} | {c.get('mean')} | {c.get('spread')} | {c.get('loud')} | {c.get('broken')} {c.get('error') or ''} |" for c in b.get("cells") or []])
