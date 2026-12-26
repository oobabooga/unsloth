"""Head must give base's bytes in every case and rotate less where all layers of a group are unhooked."""
TITLE = "Z-Image INT8 block on the RDNA kernels: same bytes, fewer rotations"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
WANT = {"eager": 6, "compiled": 4}


def _ok(o):
    return {k: v for k, v in (o.get("cases") or {}).items() if "sha" in v}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        eager = [v for k, v in _ok(o).items() if k.endswith("eager")]
        good = bool(o.get("hip")) and "gfx1151" in str(o.get("arch")) and len(eager) == 8 and all(
            v["rdna"] and v["finite"] and v["stock_repeats"] for v in eager)
        out.append((f"{name}: 8 eager cases ran on the RDNA kernels", good, str(o.get("fatal") or f"{len(eager)} eager, broken {o.get('broken')}")[-600:]))
    base = _ok(obs.get("base") or {})
    out.append(("base rotates all 7 inputs", bool(base) and all(v["rotq"] == 7 for v in base.values()), str({k: v["rotq"] for k, v in base.items()})))
    return out


def table(obs):
    b, h = ((obs.get(n) or {}).get("cases") or {} for n in ("base", "head"))
    rows = ["| case | base sha / rotations | head sha / rotations | head vs stock eager rel |", "|---|---|---|---|"]
    for k in sorted(set(b) | set(h)):
        x, y = b.get(k, {}), h.get(k, {})
        err = (y.get("error") or x.get("error") or "")[-200:].replace("\n", " ").replace("|", "/")
        rows.append(f"| {k} | {x.get('sha')} / {x.get('rotq')} | {y.get('sha')} / {y.get('rotq')} | {y.get('rel_stock_eager')} {err} |")
    return "\n".join(rows)


def _problems(base, head):
    b, h = _ok(base), _ok(head)
    out = [f"{k}: missing on head" for k in b if k not in h]
    out += [f"{k}: bytes differ (rel {h[k]['rel_stock_eager']:.2e})" for k in b if k in h and b[k]["sha"] != h[k]["sha"]]
    for k, v in h.items():
        want = 7 if k.startswith("streamed") else WANT[k.rsplit("/", 1)[1]]
        if v["rotq"] != want:
            out.append(f"{k}: {v['rotq']} rotations, expected {want}")
    return out


def head_is_worse(base, head):
    p = _problems(base, head)
    return bool(p), "; ".join(p) or f"{len(_ok(head))} cases: same bytes, fewer rotations"


def state_is_fixed(name, o):
    ok = len(_ok(o)) >= 8
    return ok, "" if ok else "cases missing"
