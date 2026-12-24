"""Criteria: ways to go on after a cut thought. Descriptive: both states are shards of one comparison."""
TITLE = "A thought the window cuts: ways to go on"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    rows = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("runs", [])]; cut = {(r["id"], r["W"]) for r in rows if r["arm"] != "full"}
    out = ["| window | arm | right | of | forced | cuts | tokens |", "|" + "---|" * 7]
    for W in sorted({w for _, w in cut}):
        for arm in dict.fromkeys(r["arm"] for r in rows):
            rs = [r for r in rows if r["arm"] == arm and (r["id"], W) in cut and r["W"] in (0, W)]
            if rs: out.append(f"| {W} | {arm} | {sum(r['ok'] for r in rs)} | {len(rs)} | {sum(r['forced'] for r in rs)} | {sum(r.get('cuts', 0) for r in rs)/len(rs):.1f} | {sum(r['gen'] for r in rs)/len(rs):.0f} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
