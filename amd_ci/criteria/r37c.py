#!/usr/bin/env python3
"""Criteria for probes/r37c_probe.py: Cancel answers within 1 s on the head, leaves no memory, and a whole load still works."""
TITLE = "Cancel while the weights go onto the card, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _r(o, word): return [x for x in (o or {}).get("runs") or [] if x["name"].startswith(word)]
def gates(obs):
    b, h = obs.get("base"), obs.get("head")
    return [("whole loads work on both", all(len(w) >= 3 and all(x.get("loaded") for x in w) for w in (_r(b, "whole"), _r(h, "whole"))), str([(x.get("load_s"), x.get("error")) for o in (b, h) for x in _r(o, "whole")])),
            ("cancelled in the copy", any(x.get("cancel_s") is not None and x.get("at_cancel_mib", 0) > 0 for x in _r(h, "early")), str([(x.get("cancel_s"), x.get("at_cancel_mib")) for x in _r(h, "early") + _r(h, "cancel")]))]
def head_is_worse(base, head):
    why = [f"{x['name']}: {x.get('cancel_s')} s" for x in _r(head, "cancel") + _r(head, "early") if x.get("cancel_s") is None and not x.get("loaded") or (x.get("cancel_s") or 0) > 1]
    why += [f"{x['name']}: {x['allocated_after']} MiB left" for x in (head or {}).get("runs") or [] if x.get("allocated_after", 0) > 64]
    return bool(why), "; ".join(why) or "answers within 1 s, nothing left behind"
def table(obs):
    k = ("load_s", "to_first_copy_s", "copy_s", "at_cancel_mib", "cancel_s", "allocated", "offload", "allocated_after", "reserved_after", "threads_after", "status_after", "error")
    rows = ["| state | run | " + " | ".join(k) + " |", "|---" * (len(k) + 2) + "|"]
    for s in ("base", "head"):
        for x in (obs.get(s) or {}).get("runs") or []: rows.append(f"| {s} | {x['name']} | " + " | ".join(str(x.get(n))[:160].replace("|", "/") for n in k) + " |")
    return "\n".join(rows)
