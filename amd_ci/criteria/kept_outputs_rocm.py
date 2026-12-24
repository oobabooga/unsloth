"""Criteria: a replay that reuses kept outputs gives the gradients and losses of a full replay on this AMD card. Speed is reported, not judged."""
TITLE = "QLoRA with offloaded layers: replays reuse kept outputs, synthetic packed GGUF MoE on gfx1151"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
FLOOR = 1e-6


def _ok(v): return isinstance(v, dict) and len(v.get("rows") or ()) == 6


def _wrong(obs):
    """Reuse against the same op with a full replay: no more than that arm differs from its own repeat. The op against the separate
    ops: bf16 rounding (6% of a gradient's norm, as in the unit test)."""
    bad = []
    for name in ("small", "big"):
        c = (obs.get("cases") or {}).get(name)
        if not _ok(c): bad.append(f"{name}: {str(c)[:500]}"); continue
        noise = max(FLOOR, 3 * max(r["rel_op"] for r in c["rows"] if r["arm"] == "op"))
        bad += [f"{name}: reuse gradient {r['rel_op']:.2e} over {noise:.1e}" for r in c["rows"] if r["arm"] == "keep" and r["rel_op"] > noise]
        bad += [f"{name}: op gradient {r['rel']:.2e} over 6e-2" for r in c["rows"] if r["arm"] == "op" and r["rel"] > 0.06]
    t = ((obs.get("cases") or {}).get("big") or {}).get("train") if isinstance((obs.get("cases") or {}).get("big"), dict) else None
    if not _ok(t): return bad + ["train did not finish"]
    off = [r["losses"] for r in t["rows"] if r["arm"] == "op"]; noise = max(1e-4, 3 * max(abs(x - y) for x, y in zip(*off)))
    for r in t["rows"]:
        worst = max(abs(x - y) for x, y in zip(r["losses"], off[0]))
        if r["arm"] == "keep" and worst > noise: bad.append(f"train: loss {worst:.2e} over {noise:.1e}")
    return bad


def _taken(obs):
    c = (obs.get("cases") or {}).get("big"); t = c.get("train") if isinstance(c, dict) else None
    return [{k: v for k, v in r["stats"].items() if k.startswith("taken_")} for r in t["rows"] if r["arm"] == "keep"] if _ok(t) else []


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s} finished", o.get("rc") == 0 and len(o.get("cases") or {}) == 2, f"rc={o.get('rc')} {str(o.get('log_tail'))[-300:] if o.get('rc') else ''}"))
        out.append((f"{s} imported its own zoo", str(o.get("zoo")).replace(chr(92), "/").startswith(str(o.get("checkout")).replace(chr(92), "/")), str(o.get("zoo"))))
        out.append((f"{s} ran on an AMD card", bool(o.get("hip")) and bool(o.get("device")), f"{o.get('device')} {o.get('torch')}"))
    out.append(("only the head core has the change", (obs.get("head") or {}).get("core_has") is True and (obs.get("base") or {}).get("core_has") is False, ""))
    t = _taken(obs.get("head") or {})
    out.append(("head: every run with the switch on reused outputs of experts and linears", len(t) == 2 and all(x.get("taken_experts", 0) > 0 and x.get("taken_linear", 0) > 0 for x in t), str(t)))
    rows = [r for c in ((obs.get("head") or {}).get("cases") or {}).values() if _ok(c) for r in c["rows"] + (c.get("train") or {}).get("rows", [])]
    out.append(("head: nothing reused with the switch off", bool(rows) and not any(k.startswith("taken_") for r in rows if r["arm"] != "keep" for k in r["stats"]), ""))
    return out


def head_is_worse(base, head):
    b, h = _wrong(base), _wrong(head)
    return bool(h) and not (b and set(x.split(":")[0] for x in h) <= set(x.split(":")[0] for x in b)), "; ".join(h) or "gradients and losses as a full replay" + (f"; base: {b}" if b else "")


def table(obs):
    rows = ["| state | arm | s / step (median, min, max) | peak GPU GiB | free RAM GiB | kinds | reused |", "|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        c = ((obs.get(s) or {}).get("cases") or {}).get("big"); t = c.get("train") if isinstance(c, dict) else None
        for r in (t or {}).get("rows", []) if isinstance(t, dict) else []:
            rows.append(f"| {s} | {r['arm']} | {r['step_s']} ({r['spread'][0]}, {r['spread'][1]}) | {r['peak_gib']} | {r['free_ram_gib']} | {r['phase']} {r['kinds']} | {sum(v for k, v in r['stats'].items() if k.startswith('taken_'))} |")
        for name, c in ((obs.get(s) or {}).get("cases") or {}).items():
            rows.append(f"| {s} {name} gradients | " + (", ".join(f"{r['arm']} {r['rel']:.1e} / {r['rel_op'] if r['rel_op'] is None else format(r['rel_op'], '.1e')}" for r in c["rows"]) if _ok(c) else str(c)[:700].replace("|", "/")) + " | | | | | |")
    return chr(10).join(rows)
