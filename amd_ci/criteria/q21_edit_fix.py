"""Criteria for q21_edit_probe: base fails Edit and Reference with the reported dtype error, head renders both."""
TITLE = "Qwen-Image-2.1 GGUF Edit / Reference, fp16, encoder left on disk"
MODE = "differential"
NEEDS = ["gpu", "nvidia", "windows"]
STEPS = ("txt2img", "edit", "reference")


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _step(o, n):
    return (o.get("steps") or {}).get(n) or {}


def _good(o, n):
    s = _step(o, n)
    return bool(s.get("ok")) and s["extrema"][0] != s["extrema"][1]


def gates(obs):
    out = []
    for n, o in _states(obs).items():
        st = o.get("status") or {}
        out += [
            (f"{n}: loaded", not o.get("fatal"), str(o.get("fatal") or st)),
            (f"{n}: ROCm torch", bool(o.get("hip")), str(o.get("hip"))),
            (f"{n}: encoder layers left on disk", (o.get("streamed_layers") or 0) > 0, str(o.get("streamed_layers"))),
            (f"{n}: fp16", "float16" in str(st.get("dtype")), str(st.get("dtype"))),
            (f"{n}: text to image renders", _good(o, "txt2img"), str(_step(o, "txt2img"))),
        ]
    return out


def table(obs):
    s = _states(obs)
    rows = ["| | " + " | ".join(s) + " |", "|---|" + "---|" * len(s)]
    for n in STEPS:
        rows.append(f"| {n} | " + " | ".join("OK" if _good(o, n) else str(_step(o, n))[:300] for o in s.values()) + " |")
    return "\n".join(rows)


def base_shows_defect(base):
    errs = [str(_step(base, n).get("error")) for n in ("edit", "reference")]
    return all("scalar type" in e or "dtype" in e for e in errs), "; ".join(errs)


def head_is_fixed(head):
    bad = [n for n in STEPS if not _good(head, n)]
    return not bad, "all three render" if not bad else "failing: " + ", ".join(f"{n}: {_step(head, n)}" for n in bad)
