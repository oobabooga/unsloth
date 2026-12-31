TITLE = "Claude Desktop alias launch on Windows: is a failed start reported?"
MODE = "differential"
NEEDS = ["windows"]
MODES = ("ok", "slow", "crash", "reject", "flaky")

def _s(obs): return {k: v for k, v in obs.items() if not k.startswith("_")}

def gates(obs):
    out = []
    for n, o in _s(obs).items():
        c = o.get("cells") or {}
        out.append((f"{n}: ran on Windows", o.get("platform") == "win32", str(o.get("platform"))))
        out.append((f"{n}: stand-ins compiled", bool((o.get("compile") or [0])[0]), str(o.get("compile"))))
        out.append((f"{n}: alias ran with the context env in every cell",
                    all((c.get(m) or {}).get("window") == "131072" for m in MODES), str({m: (c.get(m) or {}).get("window") for m in MODES})))
        out.append((f"{n}: stand-in alive only where it should be",
                    all(bool((c.get(m) or {}).get("alive")) == (m not in ("crash", "reject")) for m in MODES), str({m: (c.get(m) or {}).get("alive") for m in MODES})))
    return out

def table(obs):
    rows = ["| state | cell | error | seconds | checks | alive |", "|---|---|---|---|---|---|"]
    for n, o in _s(obs).items():
        for m, c in (o.get("cells") or {}).items():
            rows.append(f"| {n} | {m} | {c['error']} | {c['seconds']} | {c['checks']} | {c['alive']} |")
    return "\n".join(rows)

def _err(o, m): return ((o.get("cells") or {}).get(m) or {"error": "no cell"})["error"]

def base_shows_defect(o): return _err(o, "crash") is None and _err(o, "reject") is None

def head_is_fixed(o):
    return all(_err(o, m) is None for m in ("ok", "slow", "flaky")) and all("confirm" in (_err(o, m) or "") for m in ("crash", "reject"))
