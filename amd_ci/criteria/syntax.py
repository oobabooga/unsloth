"""Criteria: does a model repair a Python file that a call has just broken, with this tree's results?"""
TITLE = "What a model does after a call that broke a Python file"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | group | tree | runs | told | parses after the next call | at the end | tokens |", "|" + "---|" * 8]
    for k in dict.fromkeys((r["key"], r["group"]) for s in ("base", "head") for r in (obs.get(s) or {}).get("runs", [])):
        for s in ("base", "head"):
            rs = [r for r in (obs.get(s) or {}).get("runs", []) if (r["key"], r["group"]) == k]
            if rs: out.append(f"| {k[0]} | {k[1]} | {s} | {len(rs)} | {sum(r['told'] for r in rs)} | {sum(bool(r['steps']) and r['steps'][0]['ok'] for r in rs)} | {sum(r['end_ok'] for r in rs)} | {sum(r['tokens'] for r in rs) // len(rs)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
