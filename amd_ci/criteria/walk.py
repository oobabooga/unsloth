"""Criteria: prompts of the tool loop rendered with every family's template: no refusal, no text lost, none twice."""
TITLE = "Prompts of a long run in every family's template"
MODE = "regression"
NEEDS = ["gpu"]


def _bad(obs, arm): return {(r["fam"], r["scene"], r["ctx"]) for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", []) if r["arm"] == arm and (r.get("err") or r.get("refused") or r.get("nbad"))}


def gates(obs): return [(f"{s} ran", bool((obs.get(s) or {}).get("rows")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('rows') or [])} rows, rc {(obs.get(s) or {}).get('rc')}") for s in ("base", "head")]


def table(obs):
    out = ["| arm | rows | prompts | refused | with a finding | errors |", "|---|---|---|---|---|---|"]
    for arm in ("base", "head", "open"):
        rs = [r for s in ("base", "head") for r in (obs.get(s) or {}).get("rows", []) if r["arm"] == arm]
        out.append(f"| {arm} | {len(rs)} | {sum(r.get('requests') or 0 for r in rs)} | {sum(r.get('refused') or 0 for r in rs)} | {sum(bool(r.get('nbad')) for r in rs)} | {sum(bool(r.get('err')) for r in rs)} |")
    return "\n".join(out)


def head_is_worse(base, head):
    obs = {"base": base, "head": head}; new = _bad(obs, "head") - _bad(obs, "base")
    return bool(new), f"new findings: {sorted(new)[:12]}"
