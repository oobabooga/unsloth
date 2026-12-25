"""Criteria: what the server kept of a chat. Both states run the same code (flags may differ), so nothing is judged but that it ran."""
TITLE = "Prompt cache of llama-server after a change"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:400]) for s in ("base", "head")]
def table(obs):
    out = ["| state | model | flags | size | request | prompt | shared | from cache | processed | ms |", "|" + "---|" * 10]
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("rows", []):
            if "the prompt before" not in r["what"]: out.append(f"| {s} | {r['model'].split('/')[-1]} | {' '.join(r['extra'])} | {r['size']} | {r['what']} | {r['total']} | {r['shared']} | {r['cache_n']} | {r['prompt_n']} | {r['prompt_ms']} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
