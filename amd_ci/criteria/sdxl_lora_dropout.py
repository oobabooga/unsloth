"""Criteria for sdxl_lora_dropout_probe.py: one seed gives one picture with a LoRA trained with dropout."""
TITLE = "SDXL with a LoRA trained with dropout: one seed, one picture"
MODE = "differential"
NEEDS = ["gpu", "nvidia", "exclusive_gpu"]
OWN = ("dropout file, twice", "at half strength, twice", "taken off and put on again", "compiled, twice",
       "dropout file against the same LoRA without")


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        d = o.get("diffs") or {}
        out.append((f"{name}: ran to the end", not o.get("error") and all(k in d for k in OWN), str(o.get("error"))[-600:]))
        out.append((f"{name}: ROCm GPU", bool(o.get("hip")), str(o.get("gpu"))))
        c = d.get("control: trained without dropout, twice") or {}
        out.append((f"{name}: rendering repeats without dropout", c.get("max") == 0, str(c)))
        c = d.get("control: LoRA against no LoRA") or {}
        out.append((f"{name}: the LoRA changes the picture", (c.get("mean") or 0) > 1, str(c)))
    return out


def table(obs):
    st = _states(obs)
    rows = ["| mean / max difference of 255, pixels moved | " + " | ".join(st) + " |", "|---|" + "---|" * len(st)]
    keys = list(dict.fromkeys(k for o in st.values() for k in (o.get("diffs") or {})))
    for k in keys:
        rows.append(f"| {k} | " + " | ".join("{mean} / {max}, {pixels}".format(**o["diffs"][k]) if k in (o.get("diffs") or {}) else "-" for o in st.values()) + " |")
    rows.append("| live dropouts | " + " | ".join(str(o.get("live_dropouts")) for o in st.values()) + " |")
    return "\n".join(rows)


def base_shows_defect(o):
    d = (o.get("diffs") or {}).get("dropout file, twice") or {}
    return (d.get("max") or 0) > 0, str(d)


def head_is_fixed(o):
    d = o.get("diffs") or {}
    bad = {k: d.get(k) for k in OWN if (d.get(k) or {"max": 1})["max"] != 0}
    return not bad and o.get("live_dropouts") == 0, str(bad or "all zero")
