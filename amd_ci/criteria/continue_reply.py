"""Criteria: a continued reply keeps the space or line break it goes on with."""
TITLE = "Replies cut before a word and continued"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s} finished", o.get("rc") == 0 and len(o.get("rows", [])) > 0, str(o.get("setup"))[:900]))
        out.append((f"{s} used this checkout", any("TREE" in x and f"/{s}/" in x for x in o.get("setup", [])), ""))
    return out
def _count(o, repo, kind, key): r = [x for x in o["rows"] if x["repo"] == repo and x["kind"] == kind]; return sum(x[key] for x in r), len(r)
def table(obs):
    out = ["| model | cut before a | state | goes on with it | words glued together |", "|---|---|---|---|---|"]
    for repo in dict.fromkeys(x["repo"] for x in obs["head"]["rows"]):
        for kind in ("space", "line break"):
            for s in ("base", "head"): k, n = _count(obs[s], repo, kind, "kept"); g = _count(obs[s], repo, kind, "glued")[0]; out.append(f"| {repo} | {kind} | {s} | {k} of {n} | {g} |")
    return "\n".join(out)
def head_is_worse(base, head):
    g = lambda o: sum(x["glued"] for x in o["rows"]); return g(head) > g(base), f"words glued together: {g(base)} -> {g(head)}"
