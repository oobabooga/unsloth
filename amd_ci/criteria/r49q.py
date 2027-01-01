"""FLUX.3 klein redraws a picture on the loaded pipeline; Create, Edit and Reference stay as on main."""
TITLE = "FLUX.3 klein: Transform, Inpaint, Extend, Upscale, gfx1151"
MODE = "regression"
NEEDS = []
def _p(o): return (o or {}).get("pictures") or {}
def gates(obs):
    return [(f"{s}: ran to the end without an error", bool((obs.get(s) or {}).get("done")) and not (obs.get(s) or {}).get("error") and not (obs.get(s) or {}).get("errors"), str((obs.get(s) or {}).get("error") or (obs.get(s) or {}).get("errors") or "")[:900]) for s in ("base", "head")]
def head_is_worse(base, head):
    b, h = _p(base), _p(head); both = [k for k in b if k in h]; other = [k for k in both if b[k]["sha"] != h[k]["sha"]]; out = [k for k, x in h.items() if x.get("outside_changed")]
    return bool(out), f"{len(both) - len(other)} of {len(both)} Create / Edit / Reference pictures have the same bytes (other: {', '.join(other) or 'none'}); pixels changed far outside the mark: {', '.join(out) or 'none'}"
def table(obs):
    rows = ["| state | picture | s | size | peak GiB | changed outside | mean change inside | bytes |", "|---|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        for k, x in _p(obs.get(s)).items(): rows.append(f"| {s} | {k} | {x['s']} | {x['size']} | {x['peak_gib']} | {x.get('outside_changed', '-')} | {x.get('inside_mean', '-')} | {x['sha']} |")
    return "\n".join(rows)
