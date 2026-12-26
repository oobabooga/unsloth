"""Criteria: what the model does next, per arm. Descriptive; judged offline."""
import collections, re
TITLE = "The next call after a compaction, with and without one line on the own file"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): r = (obs.get("base") or {}).get("rows") or []; return [("replies", bool(r) and sum(bool(x["error"]) for x in r) < len(r) / 20, f"{len(r)} rows, {sum(bool(x['error']) for x in r)} errors")]
def table(obs):
    c = collections.defaultdict(collections.Counter)
    for x in (obs.get("base") or {}).get("rows", []): c[x["model"][-20:], x["kind"], x["arm"]]["module" if x["calls"] and len(set(re.findall(r"def (\w+)\(", x["calls"][0][1]))) >= 3 else x["calls"][0][0] if x["calls"] else "no call"] += 1
    return "\n".join(f"- {k}: {dict(v)}" for k, v in c.items())
def head_is_worse(base, head): return False, "one arm"
