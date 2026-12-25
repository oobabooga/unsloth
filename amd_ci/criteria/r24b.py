#!/usr/bin/env python3
"""Criteria for probes/r24b_probe.py: every start valid, the packed layers in use only on head, the same outputs; the table has the times."""
TITLE = "LTX-2.3 GGUF: load with packed text connectors (P) against main (M)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _run(x, name): return [h for h in x.get("hook") or [] if h.get("run") == name]
def _load(x, name): return next((h for h in x.get("hook") or [] if h.get("load") == name), {})


def _ok(x):
    c = _run(x, "connectors")
    if not x["want"]: return not x.get("error") and bool(_load(x, "load_ltx23_connectors")) and (_load(x, "load_ltx23_connectors")["s"] < 0.5) == (x["arm"] == "P")
    return not x.get("error") and len(x["clips"]) >= x["want"] and bool(c) and (c[0].get("packed", 0) > 0) == (x["arm"] == "P")


def _outputs(x): return [h["sha"] for h in x.get("hook") or [] if h.get("run")], [c["sha"] for c in x["clips"]]


def gates(obs):
    h = obs.get("head") or {}; runs = h.get("runs") or []
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("every start valid", bool(runs) and all(map(_ok, runs)), str([(x["arm"], _ok(x), x.get("error")) for x in runs])[:600])]


def head_is_worse(base, head):
    runs = head.get("runs") or []; full = max(runs, key = lambda x: len(x["clips"])); m, f = _outputs(full)
    bad = [x["n"] for x in runs if _outputs(x)[1] != f[: len(x["clips"])] or _outputs(x)[0] != m[: len(_outputs(x)[0])]]
    t = {k: [x["load_s"] for x in runs if x["arm"] == k] for k in "MP"}
    return bool(bad), f"outputs differ in starts {bad}; load s main {t['M']} patch {t['P']}"


def table(obs):
    rows = ["| start | arm | load s | assembly s | connectors s | own RAM peak / after load MiB | card after load MiB | clips s | first step at s | connectors run s |", "|" + "---|" * 10]
    for x in (obs.get("head") or {}).get("runs") or []:
        m = x.get("load_mem") or {}
        rows.append(f"| {x['n']} | {x['arm']} | {x.get('load_s')} | {_load(x, 'load_ltx23_pipeline').get('s')} | {_load(x, 'load_ltx23_connectors').get('s')} | {m.get('private_peak')} / {m.get('private_end')} | {m.get('card_mib')} | {[c['s'] for c in x['clips']]} | {[(c['steps_at'] or [None])[0] for c in x['clips']]} | {[h['s'] for h in _run(x, 'connectors')]} {x.get('error') or ''} |")
    return "\n".join(rows)
