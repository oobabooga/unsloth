"""Criteria: ways to go on after a cut tool call. Descriptive: the two states are two models with the same arms."""
TITLE = "A tool call the window cuts: ways to go on"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]
def table(obs):
    out = ["| model | functions in the file | arm | files | functions right | of | file parses | call closed | written twice | cuts |", "|" + "---|" * 10]
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", []); model = next((x[6:] for x in (obs.get(s) or {}).get("setup", []) if x.startswith("model ")), s); cut = {(r["size"], r["i"]) for r in rows if r["arm"] != "full"}
        for size in sorted({r["size"] for r in rows}):
            for arm in dict.fromkeys(r["arm"] for r in rows):
                rs = [r for r in rows if r["arm"] == arm and r["size"] == size and (size, r["i"]) in cut]
                if rs: out.append(f"| {model} | {size} | {arm} | {len(rs)} | {sum(sum(r['ok']) for r in rs)} | {len(rs)*size} | {sum(bool(r['syntax']) for r in rs)} | {sum(r['closed'] for r in rs)} | {sum(r['twice'] for r in rs)} | {sum(r['cuts'] for r in rs)/len(rs):.1f} |")
    return "\n".join(out)
def head_is_worse(base, head): return False, "descriptive"
