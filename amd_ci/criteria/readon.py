"""Criteria: how often a model reads on in a page that came back in part, per wording of the notice. The two states are two models."""
TITLE = "Does the model read on? Six notices"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]


def table(obs):
    out = []
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", []); arms = list(dict.fromkeys(r["arm"] for r in rows)); model = next((x[6:] for x in (obs.get(s) or {}).get("setup", []) if x.startswith("model ")), s)
        for th in sorted({r["think"] for r in rows}):
            out += ["", f"**{model}, thinking {th}: reads on (of)**", "", "| case | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 1)]
            for name in dict.fromkeys(r["name"] for r in rows):
                cells = [[r for r in rows if r["think"] == th and r["arm"] == arm and r["name"] == name] for arm in arms]
                out.append(f"| {name} | " + " | ".join(f"{sum(r['did'] == 'reads on' for r in c)} ({len(c)})" for c in cells) + " |")
            for did in ("wrong place", "another call", "answers", "nothing", "error"):
                out.append(f"| all: {did} | " + " | ".join(str(sum(r["did"] == did for r in rows if r["think"] == th and r["arm"] == arm)) for arm in arms) + " |")
    return "\n".join(out)


def head_is_worse(base, head): return False, "descriptive"
