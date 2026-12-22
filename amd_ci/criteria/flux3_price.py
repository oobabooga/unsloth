"""Head prices the root-encoder cache main refuses, and never prices a load below what the card then holds."""
TITLE = "FLUX.3 klein FP8 fit price against the real load"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu"]
SLACK = 64


def cases(o):
    return (o or {}).get("cases") or {}


def under(o):
    """Loads whose weights, or whose 1024x1024 render, took more than the price said."""
    return [n for n, c in cases(o).items() if c.get("price_mib") and (
        c["price_mib"] + SLACK < (c.get("held_mib") or 0) or c["price_total_mib"] < (c.get("render_peak_mib") or 0))]


def gates(obs):
    out = []
    for n, o in obs.items():
        if n.startswith("_"):
            continue
        bad = {k: str(c.get("error") or c.get("load_error"))[-200:] for k, c in cases(o).items() if c.get("error") or c.get("phase") == "error"}
        out.append((f"{n}: every case ran", len(cases(o)) >= 5 and not bad, str(bad)))
        out.append((f"{n}: unified memory GPU", all(c.get("memory_kind") == "unified_memory" for c in cases(o).values()), str(o.get("gpu"))))
    return out


def table(obs):
    rows = ["| state | case | price weights / total MiB | loader plan | held MiB | render peak MiB | components |", "|---|---|---|---|---|---|---|"]
    for n, o in obs.items():
        if not n.startswith("_"):
            rows += [f"| {n} | {k} | {c.get('price_mib')} / {c.get('price_total_mib')} | {c.get('planned')} | {c.get('held_mib')} | {c.get('render_peak_mib')} | {c.get('components')} |" for k, c in cases(o).items()]
    return "\n".join(rows)


def base_shows_defect(o):
    return cases(o).get("root_encoder_auto", {}).get("price_mib") is None


def head_is_fixed(o):
    c = cases(o)
    return len(c) >= 5 and all(x.get("price_mib") for x in c.values()) and all(x.get("render_peak_mib") for x in c.values()) and not under(o)


def state_is_fixed(name, o):
    return len(cases(o)) >= 5 and all(x.get("price_mib") for x in cases(o).values())
