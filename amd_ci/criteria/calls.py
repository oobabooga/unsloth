"""Criteria: long file writes with auto-compaction off, base versus head."""
TITLE = "Long file writes with auto-compaction off"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs): return [(f"{s} ran every model", bool((obs.get(s) or {}).get("rows")) and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:400]) for s in ("base", "head")] + [(f"{s} really shortened calls", sum(r.get("shortened", 0) for r in (obs.get(s) or {}).get("rows", [])) > 0, str([r.get("shortened") for r in (obs.get(s) or {}).get("rows", [])])) for s in ("base", "head")]
def table(obs):
    out = ["| state | model | runs | files written | told right | calls | read | cached | read s | errors |", "|" + "---|" * 10]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("rows", [])
        for m in dict.fromkeys(r["model"] for r in rows):
            g = [r for r in rows if r["model"] == m]; t = lambda k: round(sum(r[k] for r in g), 1)
            out.append(f"| {s} | {m.split('/')[-1]} | {len(g)} | {t('wrote')} | {t('right')} | {t('calls')} | {t('read')} | {t('cached')} | {t('read_s')} | {sum(bool(r['error']) or r['stopped'] for r in g)} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "not judged"
