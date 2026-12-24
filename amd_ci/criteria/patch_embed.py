"""Base stalls on a new size (seconds); head must not, with every size and the empty batch working."""
TITLE = "Patch embedding at new image sizes"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _st(obs): return {k: v for k, v in obs.items() if not k.startswith("_")}
def gates(obs):
    out = []
    for n, o in _st(obs).items():
        out += [(f"{n}: ran on ROCm", bool(o.get("hip")) and not o.get("error"), str(o.get("error") or o.get("gpu")))]
    b = obs["base"]["sizes"]
    out.append(("base stalls on a new size", b["320"].get("s", 0) > 1, str(b["320"])))
    return out
def table(obs):
    s = _st(obs); rows = ["| patches | " + " | ".join(s) + " |", "|---|" + "---|" * len(s)]
    for k in ("0", "64", "320", "16384"):
        rows.append(f"| {k} | " + " | ".join(str(o.get("sizes", {}).get(k)) for o in s.values()) + " |")
    rows.append("| meta | " + " | ".join(str(o.get("meta_shape")) for o in s.values()) + " |")
    rows.append("| installed | " + " | ".join(str(o.get("installed")) for o in s.values()) + " |")
    return "\n".join(rows)
def head_is_worse(base, head):
    bad = [f"{k}: {v}" for k, v in head["sizes"].items() if v.get("error") or v.get("s", 9) > 3]
    if head.get("installed") != 1: bad.append("not installed")
    if head.get("meta_shape") != [4, 1024, 1, 1, 1]: bad.append("meta")
    for k in ("64", "320"):
        if head["sizes"][k].get("rel_err", 9) > 1.5 * base["sizes"][k].get("rel_err", 0): bad.append(k + " less accurate")
    return bool(bad), "; ".join(bad) or "every size runs at once"
