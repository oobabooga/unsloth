"""Criteria: which models' formats llama-server can carry on inside a call. Descriptive."""
TITLE = "A half-written tool call goes on in the model's own format"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | cases | the joined arguments parse | start kept | errors |", "|---|---|---|---|---|"]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", [])
        for m in dict.fromkeys(r["model"] for r in rows):
            x = [r for r in rows if r["model"] == m]; out.append(f"| {m} | {len(x)} | {sum(bool(r.get('parses')) for r in x)} | {sum(bool(r.get('kept')) for r in x)} | {sum(bool(r.get('error')) for r in x)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
