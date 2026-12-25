"""Criteria: API requests without a compaction, base versus head."""
TITLE = "Earlier thoughts in requests that go through no fit"
MODE = "regression"
NEEDS = ["gpu"]
rows = lambda o, s, k="rows": {(r["case"], r["seed"]): r for r in (o.get(s) or {}).get(k, [])}
def gates(obs): return [(f"{s} ran", len(rows(obs, s)) == 12 and all(x.endswith("rc 0") for x in (obs.get(s) or {}).get("ran", [])), str((obs.get(s) or {}).get("ran"))[:400]) for s in ("base", "head")] + [("base refuses none", not any(r["refused"] for r in rows(obs, "base").values()), "")]
def table(obs):
    A = [rows(obs, "base"), rows(obs, "head", "rows_part2"), rows(obs, "head")]
    return "\n".join(["| request | earlier thought | main | before the line | head |", "|---|---|---|---|---|"] + [f"| {k[0]} | {k[1]} | " + " | ".join(f"{a[k]['prompt']} tokens{', REFUSED' if a[k]['refused'] else ''}" if k in a else "-" for a in A) + " |" for k in A[0]])
def head_is_worse(base, head): return any(r["refused"] for r in head["rows"]), "a refused request"
