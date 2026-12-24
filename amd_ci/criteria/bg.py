"""Criteria: does a model wait for a background command whose result it needs, per wording of the notice. The two states are two models."""
TITLE = "Does the model wait for a background command it needs? Four wordings"
MODE = "regression"
NEEDS = ["gpu"]


def gates(obs):
    return [(f"{s} finished", bool((obs.get(s) or {}).get("runs")) and (obs.get(s) or {}).get("rc") == 0, f"{len((obs.get(s) or {}).get('runs') or [])} rows") for s in ("base", "head")]


def table(obs):
    out = []
    for s in ("base", "head"):
        rows = (obs.get(s) or {}).get("runs", []); arms = list(dict.fromkeys(r["arm"] for r in rows)); model = next((x[6:] for x in (obs.get(s) or {}).get("setup", []) if x.startswith("model ")), s)
        for th in sorted({r["think"] for r in rows}):
            out += ["", f"**{model}, thinking {th}: right (of)**", "", "| case | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 1)]
            for name in dict.fromkeys(r["name"] for r in rows):
                cells = [[r for r in rows if r["think"] == th and r["arm"] == arm and r["name"] == name] for arm in arms]
                out.append(f"| {name} | " + " | ".join(f"{sum(r['did'] == 'right' for r in c)} ({len(c)})" for c in cells) + " |")
            for did in ("ends", "waits for nothing", "looks", "runs it again", "stops it", "sleeps", "other call", "error"):
                out.append(f"| all: {did} | " + " | ".join(str(sum(r["did"] == did for r in rows if r["think"] == th and r["arm"] == arm)) for arm in arms) + " |")
    return "\n".join(out)


def head_is_worse(base, head): return False, "descriptive"
