"""Criteria: a new question after a tool run, with and without cache reuse, real models."""
import statistics as st
TITLE = "A new question after a tool run"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:500]) for s in ("base", "head")]
def table(obs):
    out = ["| side | model | size | flags | step | n | right | tokens read | from the cache | s to the first token (min to max) |", "|" + "---|" * 10]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows", [])
        for k in dict.fromkeys((r["model"], r["size"], " ".join(r["extra"]), r["what"]) for r in rows):
            g = [r for r in rows if (r["model"], r["size"], " ".join(r["extra"]), r["what"]) == k]; f = [r["first"] for r in g]
            out.append(f"| {s} | {k[0].split('/')[-1]} | {k[1]} | {k[2] or '-'} | {k[3]} | {len(g)} | {sum(bool(r.get('right')) for r in g)} | {st.median(r['prompt_n'] for r in g):.0f} | {st.median(r['cache_n'] for r in g):.0f} | {st.median(f):.2f} ({min(f):.2f} to {max(f):.2f}) |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
