"""Which small models give another picture after the compile results are thrown away (gfx1151)."""
TITLE = "Same seed after an empty compile store, small models, gfx1151"
MODE = "regression"
NEEDS = []
def gates(obs): b = obs.get("base") or {}; return [("the tour ran to the end", bool(b.get("done")) and not b.get("error") and bool(b.get("verdict")), str(b.get("error")))]
def head_is_worse(base, head): return False, "judged by the gates"
def table(obs):
    o = ["| model | verdict | files without / with the fixed size | repair |", "|---|---|---|---|"]
    for k, v in (((obs.get("base") or {}).get("verdict")) or {}).items(): "q" in v and "m" in v and o.append(f"| {k} | {v['verdict']} | {v['m']['files']} of {v['m']['pictures']} / {v['q']['files']} of {v['q']['pictures']} | {v['cure']} |")
    return "\n".join(o)
