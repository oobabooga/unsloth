"""Criteria: offload_layers reads only the routed experts in generate; same tokens, logits and gradients on this AMD card."""
TITLE = "offload_layers: routed experts of offloaded MoE layers in generate, tiny models on gfx1151"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def _ok(v):
    return isinstance(v, dict)


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; c = o.get("cases") or {}
        out.append((f"{s} finished", bool(c), f"rc={o.get('rc')} {str(o.get('log_tail'))[-400:] if not c else len(c)}"))
        out.append((f"{s} imported its own zoo", str(o.get("zoo")).replace(chr(92), "/").startswith(str(o.get("checkout")).replace(chr(92), "/")), str(o.get("zoo"))))
        out.append((f"{s} ran on an AMD card", bool(o.get("hip")) and bool(o.get("device")), f"{o.get('device')} {o.get('torch')} {o.get('os')}"))
    out.append(("only the head has the change", (obs.get("head") or {}).get("has_experts") is True and (obs.get("base") or {}).get("has_experts") is False, ""))
    p = (obs.get("head") or {}).get("core_patch"); out.append(("the head core has the change", bool(p) and p[0] == 0 and p[-1] is True, str(p)))
    n = sum("slots" in str(v) for v in ((obs.get("head") or {}).get("cases") or {}).values() if _ok(v))
    out.append(("the head read routed experts", n > 0, f"{n} cases"))
    return out


def head_is_worse(base, head):
    b, h = base.get("cases") or {}, head.get("cases") or {}
    bad = [f"{k}: {str(h.get(k))[:600]}" for k in b if _ok(b[k]) and not _ok(h.get(k))]
    both = [k for k in b if not _ok(b[k])]
    return bool(bad), "; ".join(bad) or f"{sum(map(_ok, h.values()))} of {len(h)} cases exact" + (f"; failing in both: {both}" if both else "")


def table(obs):
    rows = ["| state | case | result |", "|---|---|---|"]
    for s in ("base", "head"):
        for k, v in ((obs.get(s) or {}).get("cases") or {}).items(): rows.append(f"| {s} | {k} | {str(v)[:900].replace('|', '/')} |")
    return chr(10).join(rows)
