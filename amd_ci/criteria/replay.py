"""Criteria: what follows the refusal, per text. Descriptive."""
import collections
TITLE = "The next call after the refusal 'already exists', recorded prompts, three texts"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): r = (obs.get("base") or {}).get("rows") or []; return [("replies", bool(r) and sum(bool(x["error"]) for x in r) < len(r) / 20, f"{len(r)} rows, {sum(bool(x['error']) for x in r)} errors")]
def table(obs):
    c = collections.defaultdict(collections.Counter)
    for x in (obs.get("base") or {}).get("rows", []): c[x["arm"]][x["calls"][0][0] if x["calls"] else "no call"] += 1
    return "\n".join(f"- {k}: {dict(v)}" for k, v in c.items())
def head_is_worse(base, head): return False, "one arm"
