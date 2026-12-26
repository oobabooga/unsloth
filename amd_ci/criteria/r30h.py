#!/usr/bin/env python3
"""Criteria for probes/r30h_probe.py."""
TITLE = "Start checks after a GGUF model: click to first picture of FLUX.2 klein 4B in 16 bits, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _h(obs): return obs.get("head") or {}
def gates(obs):
    h = _h(obs); R = h.get("rounds") or []; want = h.get("want") or 0
    return [("probe finished", bool(h.get("done")), str(h.get("error"))[-400:]), ("each tree is its own", h.get("trees") == {"head": True, "base": False}, str(h.get("trees"))), ("every start drew", len(R) == want and all(x.get("ok") for v in R for x in v["starts"]), str([(x["name"], x.get("error", "")[:200]) for v in R for x in v["starts"] if not x.get("ok")]))]
def head_is_worse(base, head):
    px = {}; [px.setdefault(x["name"].split("_", 2)[2], set()).add(x.get("px")) for v in head.get("rounds") or [] for x in v["starts"]]
    bad = [k for k, v in px.items() if len(v) > 1]; return bool(bad), f"pictures differ: {bad}" if bad else "measured, same pixels in every round"
def table(obs):
    o = ["| round | start | click to picture s | load s | second picture s | checks ran on the page | records after it | pixels |", "|" + "---|" * 8]
    for v in _h(obs).get("rounds") or []:
        for x in v["starts"]: o.append(f"| {x['name'].split('_')[0]} {v['tree']}, page open {v.get('wait')} s | {x['name'].split('_', 2)[2]} | {x.get('click_to_picture_s')} | {x.get('load_s')} | {x.get('second_picture_s')} | {x.get('checks_ran')} | {[(k.split('/')[1][:6], y.get('no_checks')) for k, y in x['records'].items()]} | {x.get('px')} |")
    return "\n".join(o)
