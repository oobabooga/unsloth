"""Host memory over 400 steps of vision SFT with a checkpoint every 10 steps: base grows, head levels off, steps take as long."""
TITLE = "Host memory of vision SFT with checkpoints, 400 steps"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def runs(o):
    return [r for r in (o or {}).get("runs", []) if not r["extra"]]


def growth(r):
    return r["rss"]["400"] - r["rss"]["20"]


def gates(obs):
    return [(f"{s}: two runs of 400 steps", len(runs(obs.get(s))) == 2 and all(r["steps"] == 400 and not r["error"] for r in runs(obs.get(s))), str(obs.get(s))[-300:]) for s in ("base", "head")]


def base_shows_defect(o):
    g = [growth(r) for r in runs(o)]
    return min(g) > 1000, f"RSS grew by {g} MB from step 20 to 400"


def head_is_fixed(o):
    g = [growth(r) for r in runs(o)]
    return max(g) < 150, f"RSS grew by {g} MB from step 20 to 400"


def table(obs):
    rows = ["| state | extra | RSS MB at 20 / 100 / 200 / 300 / 400 / collected | ms per step 20-120 / 300-400 |", "|---|---|---|---|"]
    for s, o in obs.items():
        for r in (o or {}).get("runs", []):
            rows.append(f"| {s} | {r['extra']} | {' / '.join(str(v) for v in r['rss'].values())} | {r['ms_first']} / {r['ms_last']} |")
    return "\n".join(rows)
