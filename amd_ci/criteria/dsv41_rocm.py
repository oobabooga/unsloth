#!/usr/bin/env python3
"""DeepSeek-V4.1 on ROCm: at the base the indexer's top-k returns indices past the row's end and the GPU faults; at the head picks equal the CPU's and generate, SFT and GRPO finish."""
TITLE = "DeepSeek-V4.1 generates and trains on gfx1151, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
def _ok(o):
    o = o or {}; bad = []; d = (o.get("diag") or {}); r = d.get("result")
    if not r or r["topk_bad"] or r["select_bad"]: bad.append(f"top-k: rc={d.get('rc')} {r or d.get('last')}")
    g = (o.get("arms") or {}).get("generate_fp32") or {}
    if g.get("rc") != 0 or len(g.get("gen") or []) != 2: bad.append(f"generate: rc={g.get('rc')}")
    for n, cs in (("train_mxfp4", ("sft", "packed", "grpo")), ("train_bf16", ("sft", "grpo"))):
        c = ((o.get("arms") or {}).get(n) or {}).get("cells") or {}
        for k in cs:
            x = c.get(k) or {}; y = x.get("out") if isinstance(x.get("out"), dict) else {}
            if x.get("status") != "ok" or y.get("nonfinite") or not y.get("grad_norm") or not all(v > 0 for v in y["grad_norm"]): bad.append(f"{n} {k}: {str(x)[:200]}")
    return bad
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; g = (o.get("arms") or {}).get("generate_fp32") or {}
        out.append((f"{s}: loaded on the GPU from its own tree", g.get("gpu") not in (None, "cpu") and str(g.get("core", "")).startswith(str(o.get("checkout"))), f"{g.get('gpu')} {g.get('core')} {g.get('error', '')[-200:]}"))
        out.append((f"{s}: top-k survey ran", bool((o.get("int64") or {}).get("result")), str((o.get("int64") or {}).get("tail"))[-300:]))
    return out
def base_shows_defect(base): return any(x.startswith(("top-k", "generate")) for x in _ok(base))
def head_is_fixed(head): return not _ok(head)
def state_is_fixed(name, obs): return not _ok(obs)
def table(obs):
    rows = []
    for s in ("base", "head"): rows += [f"{s} problems: {_ok(obs.get(s))}  "]
    rows += ["", "| top-k on the card | calls | wrong values | index out of range | index does not hold the value | first |", "|---|---|---|---|---|---|"]
    for k, v in (((obs.get("head") or {}).get("int64") or {}).get("result") or {}).items(): rows.append(f"| {k} | {v['calls']} | {v['wrong_values']} | {v['out_of_range']} | {v['index_value_mismatch']} | {v['first']} |")
    return "\n".join(rows)
