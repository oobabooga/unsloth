"""Base: the compiled flash backward stops on the stride assert. Head: it trains with flash still on."""
TITLE = "ROCm compiled flash attention backward (unsloth#17548), base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "instinct_gfx942"]


def _w(o, wheel="2.11.0+rocm7.2"):
    return (o.get("wheels") or {}).get(wheel) or {}


def _stride(r):
    return "stride" in str((r or {}).get("error"))


def gates(obs):
    out = []
    for n, o in obs.items():
        if n.startswith("_"): continue
        r = _w(o).get("layouts") or {}
        out.append((f"{n}: real ROCm flash backward ran on gfx1151", bool(r.get("ok")) and "gfx1151" in str(r.get("arch")), str(r.get("error") or r.get("torch"))))
    return out


def table(obs):
    rows = ["| state | torch | case | result |", "|---|---|---|---|"]
    for n, o in obs.items():
        if n.startswith("_"): continue
        for w, cases in (o.get("wheels") or {}).items():
            for c, r in cases.items():
                if not isinstance(r, dict):
                    if r: rows.append(f"| {n} | {w} | {c} | {str(r)[:200]} |")
                    continue
                v = r.get("value")
                if c == "layouts" and v: v = "mismatch: " + (", ".join(k for k, x in v.items() if x["match"] is False) or "none")
                rows.append(f"| {n} | {r.get('torch', w)} | {c} | " + (str(v) if r.get("ok") else str(r.get("error"))).replace("\n", " ").replace("|", "/")[:420] + " |")
    return "\n".join(rows)


def base_shows_defect(base):
    r, t = _w(base).get("attention"), _w(base).get("sft")
    return _stride(r) and _stride(t), str((t or {}).get("error"))[:300]


def head_is_fixed(head):
    w = _w(head)
    bad = [c for c in ("layouts", "attention", "repeated_head", "sft", "cache_reuse", "pytest") if not (w.get(c) or {}).get("ok")]
    bad += [k for k, x in ((w.get("layouts") or {}).get("value") or {}).items() if x["match"] is False]
    bad += [] if (w.get("attention") or {}).get("flash_after") else ["flash turned off"]
    return not bad, "; ".join(bad) or "layouts agree and the compiled attention trains with flash on"
