"""Criteria: does a failed edit_file call end in the edit, with this tree's error texts?"""
TITLE = "What a model does after a failed edit"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | think | failure | tree | runs | in the file | by edit_file | next call | lost half | broke it | tokens |", "|" + "---|" * 11]
    keys = dict.fromkeys((r["key"], r["think"], r["kind"]) for s in ("base", "head") for r in (obs.get(s) or {}).get("runs", []))
    for k in keys:
        for s in ("base", "head"):
            rs = [r for r in (obs.get(s) or {}).get("runs", []) if (r["key"], r["think"], r["kind"]) == k]; g = [r for r in rs if r["got"]]
            if rs: out.append(f"| {k[0]} | {k[1]} | {k[2]} | {s} | {len(rs)} | {len(g)} | {sum(r['got']['tool'] == 'edit_file' for r in g)} | {sum(r['got']['step'] == 1 for r in g)} | {sum(r['got']['left'] < .5 for r in g)} | {sum(bool(r['was_ok']) and r['got']['ok'] is False for r in g)} | {sum(r['tokens'] for r in rs) // len(rs)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
