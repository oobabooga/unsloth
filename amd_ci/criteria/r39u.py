#!/usr/bin/env python3
"""Criteria for probes/r39u_probe.py: a table of cells. A measurement: it passes when the cells ran and the RAM was really held; a failing model is a finding."""
TITLE = "Recommended models without PyTorch on a Windows PC with 16 GB of RAM, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _head(obs): return obs.get("head") or {}
def _wrong(c): return not c.get("may_be_gone") and (c["http"] != 200 or c["bad"] or c["ran_out_of_ram"] or (c.get("contrast") or 9) < 4)
def gates(obs):
    h = _head(obs); s = h.get("servers") or []; c = h.get("cells") or []
    return [("cells ran", any(x.get("bytes") for x in c), str([(x["model"], x["cell"], x["http"]) for x in c])[:900]), ("no PyTorch", all((x.get("system") or {}).get("torch_installed") is not True for x in s), ""), ("RAM really held", bool(s) and all(any(b.get("event") in ("holding", "released") for b in x.get("ballast") or []) for x in s), str([(x["tag"], (x.get("ballast") or [])[-1:]) for x in s])[:900])]
def head_is_worse(base, head):
    c = head.get("cells") or []; bad = [f"{x['model']} {x['cell']}: HTTP {x['http']} {str(x.get('error') or '')[:160]}{' OUT OF MEMORY IN THE LOG' if x['bad'] else ''}{' RAN OUT OF RAM' if x['ran_out_of_ram'] else ''}" for x in c if _wrong(x)] + [f"{x['tag']}: {x['error'][:200]}" for x in head.get("servers") or [] if x.get("error")]
    b = [f"{x['model']} {x['cell']}" for x in base.get("cells") or [] if _wrong(x)]
    if base.get("cells"): bad.append(f"[main alone: {len(base['cells'])} cells, wrong: {b}]")
    return False, f"measured, {len(c)} cells, findings {len(bad)}: " + "; ".join(bad) + f" | not run: {head.get('not_run')}"
def table(obs):
    rows = ["| model | cell | result | s | lowest free RAM MiB | GPU memory max MiB | engine MiB | enhanced | note |", "|" + "---|" * 9]
    for side, x in [("", x) for x in _head(obs).get("cells") or []] + [("main: ", x) for x in (obs.get("base") or {}).get("cells") or []]: rows.append(f"| {side}{x['model']} | {x['cell']} | {'WRONG ' if _wrong(x) else ''}HTTP {x['http']}{', ran out of RAM' if x['ran_out_of_ram'] else ''} | {x['s']} | {x.get('ram_free_min_mib', '')} | {(x.get('counters') or {}).get('adapter_max', x.get('chip_max', ''))} | {x.get('sd-server_private', x.get('sd-server._private', ''))} | {x.get('enhanced', '')} | {str(x.get('error') or x.get('memory_notice') or x.get('kept') or x.get('plan_gib') or '')[:220].replace('|', '/')} |")
    for x in _head(obs).get("held_lines") or []: rows.append(f"| reading | {x[:200]} | | | | | | | |")
    for x in (obs.get("base") or {}).get("pixels") or _head(obs).get("pixels") or []: rows.append(f"| {x['arm']} | {x['cell']} against today | mean {x['mean_of_255']} of 255, over 8: {x['over_8']}, {x['psnr']} dB{', sharpness ' + str(x['sharpness']) if 'sharpness' in x else ''} | | | | | | |")
    held = [x["chip_hold"] for x in _head(obs).get("servers") or [] if x.get("chip_hold")]
    rows += ["", f"Linux: the chip memory is held too: {held[0]}" if held else "The graphics chip of this PC can use far more memory (99 GB offered) than the chip of a PC with 16 GB; only the RAM is held."]
    return "\n".join(rows)
