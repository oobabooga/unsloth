"""Criteria: the generate that reads only routed experts and the replay that reuses expert outputs do not disturb each other: same tokens,
same gradients in the steps after the generate as before it, and outputs are reused in both."""
TITLE = "Expert cache in generate together with reused expert outputs in training, packed GGUF MoE on gfx1151"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def _rows(o):
    c = (o.get("cases") or {}).get("steps_generate_steps"); return c["rows"] if isinstance(c, dict) else []


def _wrong(o):
    rows = _rows(o)
    if len(rows) != 4: return [str(o.get("cases"))[:700]]
    op = [r for r in rows if r["arm"] == "op"]; bad = []
    noise = max(1e-6, 3 * max(max(r["AA"], r["vs_op"]) for r in op))
    for i, r in enumerate(rows):
        n = f"run {i} ({r['arm']})"
        if not r["tokens_equal"]: bad.append(n + ": tokens differ")
        if max(r["after"], r["after2"], r["vs_op"]) > noise: bad.append(f"{n}: gradients after the generate {r['after']:.1e} {r['after2']:.1e}, against no reuse {r['vs_op']:.1e}, noise {noise:.1e}")
        if not r["given_back"]: bad.append(n + ": the step ran without its layers back")
    return bad


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; rows = _rows(o)
        out.append((f"{s} finished", o.get("rc") == 0 and len(rows) == 4, f"rc={o.get('rc')} {str(o.get('cases'))[:300] if len(rows) != 4 else ''}"))
        out.append((f"{s} imported its own zoo", str(o.get("zoo")).replace(chr(92), "/").startswith(str(o.get("checkout")).replace(chr(92), "/")), str(o.get("zoo"))))
        out.append((f"{s} ran on an AMD card", bool(o.get("hip")) and bool(o.get("device")), f"{o.get('device')} {o.get('torch')} {o.get('os')}"))
        t = [r["taken"] for r in rows if r["arm"] == "keep"]
        out.append((f"{s}: outputs reused before and after the generate", len(t) == 2 and all(a < b < c < d for a, b, c, d in t), str(t)))
        out.append((f"{s}: nothing reused with the switch off", bool(rows) and not any(any(r["taken"]) for r in rows if r["arm"] == "op"), ""))
        out.append((f"{s}: gradients are not zero", bool(rows) and all(r["size"] > 0 for r in rows), ""))
    h, b = _rows(obs.get("head") or {}), _rows(obs.get("base") or {})
    out.append(("head: every generate read routed experts, with hits and misses", bool(h) and all(r["experts"] and r["experts"]["hits"] > 0 and r["experts"]["misses"] > 0 for r in h), str([r["experts"] for r in h][:1])))
    out.append(("base: whole layers", bool(b) and not any(r["experts"] for r in b), ""))
    return out


def head_is_worse(base, head):
    b, h = _wrong(base), _wrong(head); rb, rh = _rows(base), _rows(head)
    if rb and rh and rb[0]["tokens"] != rh[0]["tokens"]: h.append("tokens differ from the base's")
    if rb and rh and rb[0]["loss"] != rh[0]["loss"]: h.append(f"losses {rb[0]['loss']} at the base, {rh[0]['loss']} at the head")
    return bool(h) and not b, "; ".join(h) or "same tokens, same gradients before and after the generate" + (f"; base: {b}" if b else "")


def table(obs):
    rows = ["| state | arm | same step twice | after the generate | against no reuse | bitwise | reused so far | cache | kinds |", "|---|---|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        for r in _rows(obs.get(s) or {}):
            e = r["experts"] or {}
            rows.append(f"| {s} | {r['arm']} | {r['AA']:.1e} | {r['after']:.1e}, {r['after2']:.1e} | {r['vs_op']:.1e} | {r['equal']} | {r['taken']} | hits {e.get('hits')}, misses {e.get('misses')}, slots {e.get('slots')} | {r['phase']} {r['kinds']} |")
    return chr(10).join(rows)
