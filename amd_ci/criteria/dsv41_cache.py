#!/usr/bin/env python3
"""DeepSeek-V4.1 generate: the base recomputes the whole text for every token, the head reads one token per step and gives the same float32 tokens."""
TITLE = "DeepSeek-V4.1 generates with a KV cache, gfx1151, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]
FP32 = ("tiny_mxfp4_fp32", "tiny_bf16_fp32")
GEN = FP32 + ("tiny_eager_fp32", "tiny_mxfp4", "tiny_bf16", "tiny_offload4")
def _a(o, n): return ((o or {}).get("arms") or {}).get(n) or {}
def _full(new): return sum(range(64, 64 + new))
def _grpo(x): return {k: (v.get("out") if isinstance(v.get("out"), dict) else {}) for k, v in (x.get("cells") or {}).items()}
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        for n in FP32 if s == "base" else GEN:
            x = _a(o, n); out.append((f"{s} {n}: finished on the GPU, own tree", x.get("rc") == 0 and x.get("gpu") not in (None, "cpu") and str(x.get("core", "")).startswith(str(o.get("checkout"))), f"rc={x.get('rc')} {x.get('gpu')} {x.get('core')} {x.get('tail', '')[-500:]}"))
    x = _a(obs.get("head"), "tiny_offload4"); out.append(("head tiny_offload4: layers really in host RAM", x.get("swap") not in (None, "NoneType"), str(x.get("swap"))))
    return out
def base_shows_defect(base): return all(g["tokens_per_row"] == _full(g["new"] if "new" in g else 64) for n in FP32 for g in _a(base, n).get("gen") or [{"tokens_per_row": -1}])
def _problems(head, base=None):
    bad = []
    for n in GEN:
        x = _a(head, n)
        for g in x.get("gen") or [{"cache": "1", "tokens_per_row": None}]:
            if g["cache"] == "1" and g["tokens_per_row"] != 64 + 63: bad.append(f"{n}: {g['tokens_per_row']} tokens per row with the cache")
        l = x.get("logits") if isinstance(x.get("logits"), dict) else {}
        if l and l["cache"]["rel_rms"] > max(3 * l["batch"]["rel_rms"], 1e-5 if n.endswith("fp32") or n == "tiny_offload4" else 1e-2): bad.append(f"{n}: logits off by {l['cache']['rel_rms']:.1e}, two uncached runs {l['batch']['rel_rms']:.1e}")
    for n in FP32:
        x = _a(head, n)
        for b in (1, 4):
            t = x.get(f"tokens_bs{b}") or {}
            if not t or t.get("0") != t.get("1"): bad.append(f"{n} batch {b}: tokens differ with the cache")
    for n in ("grpo_mxfp4", "grpo_bf16"):
        c = _grpo(_a(head, n))
        if not ((c.get("grpo_on") or {}).get("cache_steps") or 0) > 0 or (c.get("grpo_off") or {"cache_steps": 1})["cache_steps"] != 0 or any(not (g > 0) for k in ("grpo_on", "grpo_off") for g in (c.get(k) or {}).get("grad_norm") or [0]): bad.append(f"{n}: {str(c)[:300]}")
    return bad
def head_is_fixed(head): return not _problems(head)
def state_is_fixed(name, obs): return not _problems(obs)
def table(obs):
    rows = ["| state | arm | logits cached / two uncached | same tokens, batch 1 / 4 | seconds (batch, cache: s, peak over the model GB, new graphs) |", "|---|---|---|---|---|"]
    for s in ("base", "head"):
        for n in GEN:
            x = _a(obs.get(s), n)
            if not x: continue
            l = x.get("logits") if isinstance(x.get("logits"), dict) else {}; q = lambda b: (lambda y: f"{y.get('rows_equal')}/{y.get('rows')} {y.get('first_difference')}")(x.get(f"same_bs{b}") or {})
            rows.append(f"| {s} | {n} {x.get('experts')} | {l.get('cache')} / {l.get('batch')} | {q(1)} / {q(4)} | " + "; ".join(f"{g['bs']}, {g['cache']}: {g['s']}, {g['peak_over_model_gb']}, {g['new_graphs']}" for g in x.get("gen") or []) + f" | {x.get('error', '')[-200:]}")
    h, b = obs.get("head"), obs.get("base")
    rows += ["", f"top-k variants on the card, base: {(b or {}).get('diag')}  ", f"head: {(h or {}).get('diag')}; used: {(h or {}).get('topk')}  "]; rows += [f"base and head give the same float32 tokens, {n}: " + str([(lambda u, v: u == v if u and v else 'missing')((_a(b, n).get(f'tokens_bs{k}') or {}).get('0'), (_a(h, n).get(f'tokens_bs{k}') or {}).get('1')) for k in (1, 4)]) + "  " for n in FP32]
    rows += [f"{n}: {_grpo(_a(h, n))}  " for n in ("grpo_mxfp4", "grpo_bf16")] + [f"problems at the head: {_problems(h)}"]
    return "\n".join(rows)
