#!/usr/bin/env python3
"""lm_head kept in RAM by accelerate: at the base generate / SFT / GRPO fail; at the head they finish and match lm_head on the card."""
TITLE = "Models run with lm_head in RAM on gfx1151, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
def _r(o, n): return (((o or {}).get("arms") or {}).get(n) or {}).get("r") or {}
def _bad(o, where):
    bad = []
    for api in ("fast", "model"):
        r = _r(o, f"{where}_{api}")
        for c in ("generate", "sft", "grpo"):
            x = r.get(c) or {}
            if not x.get("ok"): bad.append(f"{where} {api} {c}: {x.get('err')} {x.get('at')}")
            elif c != "generate" and not (x["out"] and all(g == g and 0 < g < 1e6 for _, g in x["out"])): bad.append(f"{where} {api} {c}: grads {x['out']}")
    return bad
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; r = _r(o, "ram_fast"); k = _r(o, "card_fast")
        out.append((f"{s}: GPU, its own tree", bool(r.get("gpu")) and str(r.get("core", "")).startswith(str(o.get("checkout"))), str(r.get("core")) + str(((o.get("arms") or {}).get("ram_fast") or {}).get("tail"))[-300:]))
        out.append((f"{s}: lm_head really in RAM / on the card", (r.get("head") or ["-"])[0] == "meta" and (k.get("head") or ["-"])[0].startswith("cuda"), f"{r.get('head')} {k.get('head')}"))
        out.append((f"{s}: runs with lm_head on the card", not _bad(o, "card"), str(_bad(o, "card"))[:400]))
    out.append(("zoo patch only at the head", (obs.get("head") or {}).get("zoo_fixed") is True and (obs.get("base") or {}).get("zoo_fixed") is False, ""))
    return out
def base_shows_defect(base): return bool(_bad(base, "ram"))
def head_is_fixed(head): return not _bad(head, "ram")
def state_is_fixed(name, obs): return not _bad(obs, "ram")
def table(obs):
    rows = ["| state | lm_head | loader | cell | result |", "|---|---|---|---|---|"]
    for s in ("base", "head"):
        for w in ("ram", "card"):
            for api in ("fast", "model"):
                r = _r(obs.get(s), f"{w}_{api}")
                for c in ("generate", "sft", "grpo", "dpo"): x = r.get(c) or {}; rows.append(f"| {s} | {w} | {api} | {c} | {str(x.get('out') if x.get('ok') else (x.get('err'), x.get('at')))[:260]} |")
    return "\n".join(rows)
