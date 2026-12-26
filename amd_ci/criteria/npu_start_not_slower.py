"""Criteria: starts and loads are not slower than at the base, nor than without the checks."""
import statistics as S

TITLE = "NPU runtime starts and model loads"
MODE = "regression"
NEEDS = ["windows"]
KEYS = ("start_ms", "load_ms", "after_ready_ms", "host_rss_mb")


def _med(state, arm, key):
    v = state["arms"].get(arm, {}).get(key) or []
    return S.median(v) if v else None


def gates(obs):
    states = {n: v for n, v in obs.items() if not n.startswith("_")}
    return [
        ("no sample failed", not any(v.get("errors") for v in states.values()), "; ".join(e for v in states.values() for e in v.get("errors", []))[:600]),
        ("every arm has 8 starts and 80 loads", all(len(a["start_ms"]) == 8 and len(a["load_ms"]) == 80 for v in states.values() for a in v.get("arms", {}).values()), ""),
    ]


def table(obs):
    rows = ["| state | arm | " + " | ".join(f"{k} median (min to max)" for k in KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
    for n, v in obs.items():
        if n.startswith("_"):
            continue
        for arm, a in v.get("arms", {}).items():
            rows.append(f"| {n} | {arm} | " + " | ".join(f"{S.median(a[k]):.0f} ({min(a[k]):.0f} to {max(a[k]):.0f})" if a[k] else "-" for k in KEYS) + " |")
    return "\n".join(rows)


def head_is_worse(base, head):
    worse = []
    for arm in ("checks", "nochecks"):
        for k in KEYS:
            b, h = _med(base, arm, k), _med(head, "checks", k)
            if b is not None and h is not None and h > b * 1.05 + (5 if k != "host_rss_mb" else 3):
                worse.append(f"{k} {h:.0f} vs {b:.0f} ({arm})")
    if worse:
        return True, "slower at the head: " + ", ".join(worse)
    return False, "starts, loads and memory are not worse than at the base or without the checks"
