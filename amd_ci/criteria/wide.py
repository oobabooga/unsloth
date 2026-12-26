"""Criteria: no test that fails alone on head passes on base."""
TITLE = "Tools, sandbox, tool loops and chat routes, base against head"
MODE = "regression"
NEEDS = []
def still(o): return {i for i, v in (o.get("again") or {}).items() if v != "passed"}
def new(obs): b, h = obs.get("base") or {}, obs.get("head") or {}; return sorted(still(h) - still(b))
def gates(obs):
    out = []
    for s in ("base", "head"): o = obs.get(s) or {}; out.append((f"{s} ran its files", bool(o.get("passed")) and o.get("rcs", {}).get("many") in (0, 1), str({k: o.get(k) for k in ("files", "files_with_results", "passed", "failed", "errors", "skipped", "secs")}) + str(o.get("rcs", {}).get("many"))))
    return out + [("nothing fails on head alone", not new(obs), str(new(obs))[:900])]
def table(obs):
    r = ["| side | files | passed | failed | errors | skipped | still failing alone |", "|---|---|---|---|---|---|---|"]
    for s in ("base", "head"): o = obs.get(s) or {}; r.append(f"| {s} | {o.get('files_with_results')} of {o.get('files')} | {o.get('passed')} | {o.get('failed')} | {o.get('errors')} | {o.get('skipped')} | {len(still(o))} |")
    return "\n".join(r + ["", "New on head: " + (", ".join(new(obs)) or "none")])
def head_is_worse(base, head): n = new({"base": base, "head": head}); return bool(n), f"{len(n)} new: {n[:5]}"
