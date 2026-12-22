"""Head must seed the hosted INT8 file (gate sees gfx1201), base must build at load, the kill switch must restore base."""
TITLE = "Qwen-Image-2.1-Turbo load: hosted INT8 seed versus at-load build"
MODE = "differential"
NEEDS = ["gpu", "rocm"]

def _r(o, n):
    return (o.get("runs") or {}).get(n) or {}

def _dit(o, n):
    return any("/transformer/" in k and v > 2**30 for k, v in (_r(o, n).get("files") or {}).items())

def gates(obs):
    out = []
    for s, o in obs.items():
        if s.startswith("_"):
            continue
        for n in {"base": ("fetch", "first", "later"), "head": ("fetch", "first", "later", "kill")}.get(s, ("fetch",)):
            r = _r(o, n)
            out.append((f"{s}/{n} ran on ROCm gfx1151, gate spoof hit", not r.get("error") and bool(r.get("hip"))
                        and r.get("real_arch") == "gfx1151" and (r.get("hits") or 0) > 0, str(r.get("error") or r.get("real_arch"))))
    return out

def table(obs):
    rows = ["| state | arm | hosted seed | dense DiT fetched | load s | renders s | home MiB | peak MiB | quant |", "|---|---|---|---|---|---|---|---|---|"]
    for s, o in obs.items():
        for n, r in (o.get("runs") or {}).items():
            rows.append(f"| {s} | {n} | {r.get('hosted_seed')} | {_dit(o, n)} | {r.get('load_s')} | {r.get('render_s')} | {r.get('home_mib')} | {r.get('peak_mib')} | {(r.get('status') or {}).get('transformer_quant')} |")
    return "\n".join(rows)

def base_shows_defect(o):
    bad = not _r(o, "first").get("hosted_seed") and _dit(o, "first")
    return bad, "base fetches the dense DiT and quantises it at load" if bad else "base already seeds the hosted file"

def head_is_fixed(o):
    ok = _r(o, "first").get("hosted_seed") and not _dit(o, "later") and not _r(o, "kill").get("hosted_seed") and not _r(o, "kill").get("error")
    return bool(ok), "head seeds the hosted file without the dense DiT; the kill switch restores the at-load build" if ok else "head did not behave as claimed"

def state_is_fixed(name, o):
    ok = _r(o, "fetch").get("hosted_seed") and not _dit(o, "fetch")
    return bool(ok), "seeds the hosted file" if ok else "did not seed the hosted file"
