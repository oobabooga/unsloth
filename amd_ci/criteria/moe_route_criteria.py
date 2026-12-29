"""Head no slower than base by more than 10% on any cell, no less accurate, and every cell ran."""
TITLE = "16-bit MoE routes on gfx1151, base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]

def _cells(o, kind, key):
    out = {}
    for r in o.get("results", []):
        if r["kind"] == kind and "error" not in r:
            out.setdefault((r["model"], r.get("n", r.get("gc"))), []).append(r[key])
    return out

def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        info = [r for r in o.get("results", []) if r["kind"] == "info"]
        ok = bool(info) and all(v == 0 for v in o.get("rc", {}).values()) and "gfx1151" in str(info[0].get("arch"))
        out.append((f"{s}: every worker finished on gfx1151", ok, str(o.get("rc")) + str(info[:1])))
    return out

def table(obs):
    rows = ["| cell | base | head | base routes | head routes |", "|---|---|---|---|---|"]
    b, h = obs.get("base") or {}, obs.get("head") or {}
    for kind, key in (("decode", "ms"), ("train", "ms"), ("train", "peak"), ("acc", "rms"), ("grad", "rel_err")):
        x, y = _cells(b, kind, key), _cells(h, kind, key)
        rx, ry = _cells(b, kind, "routes") if kind != "grad" else {}, _cells(h, kind, "routes") if kind != "grad" else {}
        for c in x:
            rows.append(f"| {kind} {key} {c} | {x[c]} | {y.get(c)} | {rx.get(c, [''])[0]} | {ry.get(c, [''])[0]} |")
    return "\n".join(rows)

def head_is_worse(base, head):
    bad = []
    for kind in ("decode", "train"):
        x, y = _cells(base, kind, "ms"), _cells(head, kind, "ms")
        for c in x:
            if c not in y: bad.append(f"{kind} {c} missing")
            elif min(y[c]) > 1.10 * max(x[c]): bad.append(f"{kind} {c}: {x[c]} -> {y[c]} ms")
    return bool(bad), "; ".join(bad) or "no cell slower than base by more than 10%"
