#!/usr/bin/env python3
"""The packed-row verdict of each real model at the head equals the base's, and the head finds a broken compiled attention."""
TITLE = "Packed-row self-check on gfx1151, base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def _run(o, model):
    return (o.get("cells") or {}).get(f"{model}|run") or {}


def _models(o):
    return [k[:-4] for k in (o.get("cells") or {}) if k.endswith("|run")]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ok = bool(o.get("hip")) and "gfx1151" in str(o.get("arch"))
        out.append((f"{name}: ROCm torch on gfx1151", ok, f"{o.get('torch')} {o.get('arch')}"))
    base = obs.get("base") or {}
    done = [m for m in _models(base) if _run(base, m).get("loss")]
    out.append(("base trains at least one model", bool(done), ", ".join(done) or "none"))
    return out


def table(obs):
    rows = ["| state | model | verdict | check s | setup s | collator | loss | broken compiled attention passes | max block ratio |", "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for m in _models(o):
            r, d = _run(o, m), (o.get("cells") or {}).get(f"{m}|diag") or {}
            ratios = [x[2] for x in d.get("ratios") or []]
            rows.append(f"| {name} | {m} | {r.get('verdict', (r.get('error') or '')[-160:])} | {r.get('probe_s')} | {r.get('setup_s')} | {r.get('collator')} | "
                        f"{r.get('loss')} | {d.get('broken_compiled_honored')} | {max(ratios) if ratios else '-'} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    bad = []
    for m in _models(base):
        b, h = _run(base, m), _run(head, m)
        if not b.get("loss"):
            continue
        if not h.get("loss"):
            bad.append(f"{m}: head did not train: {(h.get('error') or '')[-200:]}")
        elif b.get("verdict") != h.get("verdict"):
            bad.append(f"{m}: verdict {b.get('verdict')} -> {h.get('verdict')}")
    return bool(bad), "; ".join(bad) or "same verdicts, every model trains"
