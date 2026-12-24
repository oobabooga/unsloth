#!/usr/bin/env python3
"""Criteria for probes/r22i_probe.py: a table per arm; on the small PC main refuses what the change renders, without swap, with the pictures of the whole machine."""
TITLE = "Image models on a Ryzen AI PC with 32 GB of RAM, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
PICS = ("1", "2", "3", "3_again", "4", "large")
def _runs(obs): return {x["arm"]: x for x in (obs.get("head") or {}).get("runs") or []}
def gates(obs):
    q = _runs(obs); h = obs.get("head") or {}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("RAM really held", all(any(b.get("event") == "holding" for b in x.get("ballast") or []) for k, x in q.items() if x.get("small")), str({k: x.get("ballast") for k, x in q.items()})[:600]),
            ("main refuses", all("unified memory" in (x["steps"].get("load") or {}).get("error", "") for k, x in q.items() if k[0] == "M" and k != "MT"), str({k: (x["steps"].get("load") or {}).get("error") for k, x in q.items() if k[0] == "M"})[:600])]
def head_is_worse(base, head):
    q = _runs({"head": head}); why = []
    for k, x in q.items():
        s = x["steps"]
        if x.get("error"): why.append(f"{k}: {x['error'][:200]}")
        if k[0] == "P":
            if any(b.get("event") == "released" for b in x.get("ballast") or []): why.append(f"{k}: RAM ran out")
            for n in ("load",) + PICS:
                v = s.get(n) or {}
                if v.get("error"): why.append(f"{k} {n}: {v['error'][:200]}")
                if (v.get("mem") or {}).get("swapped_out_pages"): why.append(f"{k} {n}: swapped {v['mem']['swapped_out_pages']} pages")
                f = ((q.get("F" + k[1]) or {}).get("steps") or {}).get(n) or {}
                if v.get("px") and f.get("px") and v["px"] != f["px"]: why.append(f"{k} {n}: another picture than on the whole machine")
                if n in ("2", "3", "4") and v.get("s") and f.get("s") and v["s"] > 1.5 * f["s"]: why.append(f"{k} {n}: {v['s']} s against {f['s']} s")
    return bool(why), "; ".join(why) or "every picture ran, equal, without swap"
def table(obs):
    rows = ["| arm | step | s | torch peak | reserved | pool used | server RAM | lowest available RAM | swapped out | result |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, x in _runs(obs).items():
        for n, v in x["steps"].items():
            m = (v.get("meter") or [{}])[-1]; w = v.get("mem") or {}
            rows.append(f"| {k} | {n} | {v.get('s')} | {m.get('alloc_peak', '')} | {m.get('reserved_peak', '')} | {w.get('max_gtt', '')} | {w.get('max_anon', '')} | {w.get('min_available', '')} | {w.get('swapped_out_pages', '')} | {str(v.get('error') or v.get('px') or v.get('incompatible_reason') or [v.get('offload_policy'), v.get('transformer_quant'), v.get('text_encoder_quant')])[:150].replace('|', '/')} |")
    return "\n".join(rows)
