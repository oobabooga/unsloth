"""Criteria: what does a model do after a failed call, by the sentence that follows the error?"""
from collections import Counter
TITLE = "The sentence after a tool error"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | tree | failure | arm | runs | in the file | next call | searched the web next | same call again | broke it | tokens |", "|" + "---|" * 11]
    for s in ("base", "head"):
        R = (obs.get(s) or {}).get("runs", [])
        for k in dict.fromkeys((r["key"], r["kind"]) for r in R):
            for arm in dict.fromkeys(r["arm"] for r in R):
                rs = [r for r in R if (r["key"], r["kind"], r["arm"]) == (*k, arm)]; g = [r for r in rs if r["got"]]
                same = sum(any(a.get("args") and a.get("args") == b.get("args") for a, b in zip(r["steps"], r["steps"][1:])) for r in rs)
                web = sum(bool(r["steps"]) and r["steps"][0].get("tool") == "web_search" for r in rs)
                if rs: out.append(f"| {k[0]} | {s} | {k[1]} | {arm} | {len(rs)} | {len(g)} | {sum(r['got']['step'] == 1 for r in g)} | {web} | {same} | {sum(bool(r['was_ok']) and r['got']['ok'] is False for r in g)} | {sum(r['tokens'] for r in rs) // len(rs)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
