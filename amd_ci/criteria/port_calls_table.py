"""Criteria: informational table of call costs."""
import statistics as S
TITLE = "Cost of the calls in the port check"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["windows"]


def gates(obs):
    return [("measured", all(v.get("ms") for n, v in obs.items() if not n.startswith("_")), "")]


def table(obs):
    st = {n: v for n, v in obs.items() if not n.startswith("_")}
    keys = list(dict.fromkeys(k for v in st.values() for k in v["ms"]))
    rows = ["| call | " + " | ".join(st) + " |", "|---|" + "---|" * len(st)]
    rows += [f"| {k} | " + " | ".join(f"{S.median(v['ms'][k]):.2f}" if k in v["ms"] else "-" for v in st.values()) + " |" for k in keys]
    rows += ["", *(f"{n}: {v['notes']} {v['errors']}" for n, v in st.items())]
    return "\n".join(rows)


def head_is_worse(base, head):
    return False, "informational"
