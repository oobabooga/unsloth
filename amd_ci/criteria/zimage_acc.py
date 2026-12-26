"""Head's compiled block must be no further from fp32 than base's (beyond base's own spread between processes)."""
TITLE = "Z-Image INT8 block compiled on the RDNA kernels: error against fp32, base and head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
REFS = ("int8_fp32", "float_fp32")


def _rows(o, config):
    return [(k.split("/")[1], r) for k, v in sorted((o.get("runs") or {}).items()) if k.startswith(config + "/")
            for r in v.get("rows", [])]


def gates(obs):
    out = []
    for name, want in (("base", 7), ("head", 4)):
        o = obs.get(name) or {}
        runs = o.get("runs") or {}
        bad = [f"{k}: {v['error'][-400:]}" for k, v in runs.items() if v.get("error")]
        rows = _rows(o, "studio") + _rows(o, "raw")
        good = not bad and len(runs) == 6 and all(r["rdna"] and r["rotq"] == want for _, r in rows) and all(
            "gfx1151" in v["arch"] for v in runs.values())
        out.append((f"{name}: 6 fresh processes on the RDNA kernels, {want} rotations", good, "; ".join(bad) or f"{len(rows)} rows"))
    return out


def _by_seed(o, config, key):
    d = {}
    for _, r in _rows(o, config):
        d.setdefault(r["seed"], []).append(r[key])
    return d


def table(obs):
    out = ["| settings | seed | state | bytes per process | error vs fp32, same INT8 codes | error vs float block | vs eager |",
           "|---|---|---|---|---|---|---|"]
    for config in ("studio", "raw"):
        seeds = sorted(_by_seed(obs.get("base") or {}, config, "sha"))
        for s in seeds:
            for name in ("base", "head", "merge"):
                o = obs.get(name) or {}
                g = lambda k: ", ".join(x if isinstance(x, str) else f"{x:.6e}" for x in _by_seed(o, config, k).get(s, []))
                out.append(f"| {config} | {s} | {name} | {g('sha')} | {g('int8_fp32')} | {g('float_fp32')} | {g('vs_eager')} |")
    return "\n".join(out)


def head_is_worse(base, head):
    bad, note = [], []
    for config in ("studio", "raw"):
        same = _by_seed(base, config, "sha") == _by_seed(head, config, "sha")
        note.append(f"{config}: {'same bytes' if same else 'bytes differ'}")
        for ref in REFS:
            b, h = _by_seed(base, config, ref), _by_seed(head, config, ref)
            mb = sum(map(sum, b.values())) / sum(map(len, b.values()))
            mh = sum(map(sum, h.values())) / sum(map(len, h.values()))
            spread = max(max(v) - min(v) for v in b.values())
            note.append(f"{config} {ref} base {mb:.6e} head {mh:.6e} base process spread {spread:.1e}")
            if mh > mb * 1.001 + spread:
                bad.append(f"{config} {ref}: head {mh:.6e} > base {mb:.6e}")
    return bool(bad), "; ".join(bad or note)


def state_is_fixed(name, o):
    ok = bool(_rows(o, "studio"))
    return ok, "" if ok else "no rows"
