"""Criteria: every arm of the scripted runs finished. The numbers are read by hand."""
TITLE = "Studio's own time, token counts and prompt cache use per step"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    h = obs.get("head") or {}; rows = h.get("rows") or []
    return [("every arm has rows", {"before", "now", "after"} <= {r["label"] for r in rows}, f"{len(rows)} rows, {str([x[:200] for x in h.get('setup', [])])[:600]}"), ("nothing failed", not any("FAILED" in x for x in h.get("setup", [])), str([x[:300] for x in h.get("setup", []) if "FAILED" in x])[:900])]
def table(obs):
    import statistics as S
    rows = [r for r in (obs.get("head") or {}).get("rows", []) if "case" in r]; out = ["| case | arm | median s | low | high | counts |", "|---|---|---|---|---|---|"]
    for c in dict.fromkeys((r.get("model", ""), r["case"]) for r in rows):
        for arm in dict.fromkeys(r["label"] for r in rows):
            g = [r for r in rows if (r.get("model", ""), r["case"]) == c and r["label"] == arm]
            v = [r.get("cpu", r.get("gap", r.get("median"))) for r in g]
            if v: out.append(f"| {' '.join(c)} | {arm} | {S.median(v):.3f} | {min(v):.3f} | {max(v):.3f} | {g[-1].get('counts')} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "read by hand"
