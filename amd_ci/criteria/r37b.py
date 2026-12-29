#!/usr/bin/env python3
"""Criteria for probes/r37b_probe.py: after a LoRA file is replaced, base draws the old picture and head the picture of a fresh load."""
TITLE = "A replaced LoRA file, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _c(o): return (o or {}).get("cases") or {}
def gates(obs):
    h = _c(obs.get("head")); i = h.get("int8") or {}
    return [("INT8 load on the card with the LoRA", i.get("quant") == "int8" and "cuda" in str(i.get("device")), str(i)[:600]),
            ("the two files draw differently", all((h.get(k) or {}).get("fresh_vs_old", [0])[0] > 0 for k in ("int8", "bf16")), str({k: v.get("fresh_vs_old") for k, v in h.items()}))]
def head_is_worse(base, head):
    b, h = _c(base), _c(head); why = []
    for k in ("int8", "bf16"):
        if (h.get(k) or {}).get("new_vs_fresh_load", [1])[0] != 0: why.append(f"{k}: head {str(h.get(k))[:400]}")
        if (b.get(k) or {}).get("new_vs_old", [1])[0] != 0: why.append(f"{k}: base does not show the defect {str(b.get(k))[:300]}")
    return bool(why), "; ".join(why) or "head draws with the new file, base with the old one"
def table(obs):
    rows = ["| state | case | quant | slots | fuse | repeat | new vs old | new vs fresh load | fresh vs old | higher rank | error |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        for k, x in _c(obs.get(s)).items():
            rows.append(f"| {s} | {k} | " + " | ".join(str(x.get(n))[:160].replace("|", "/").replace("\n", " ") for n in ("quant", "slots", "fuse", "old_repeats", "new_vs_old", "new_vs_fresh_load", "fresh_vs_old", "higher_rank", "error")) + " |")
    return "\n".join(rows)
