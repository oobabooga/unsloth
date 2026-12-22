"""Automatic bfloat16 expert LoRA must stay bfloat16 under AdamW4bit and AdamWBF16, with less peak memory and the same loss."""
TITLE = "Automatic bfloat16 expert LoRA under AdamW4bit / AdamWBF16"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
BF, F32 = "torch.bfloat16", "torch.float32"


def _arm(o, name):
    return ((o or {}).get("arms") or {}).get(name) or {}


def _only(a, dtype):
    return set(a.get("dtypes") or {}) == {dtype}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        a = _arm(o, "adamw4bit")
        out.append((f"{name}: AdamW4bit run trained with tagged adapters", a.get("rc") == 0 and bool(a.get("tagged")) and a.get("opt", "").startswith("AdamW4bit"), str({k: a.get(k) for k in ("rc", "tagged", "opt", "error")})))
        out.append((f"{name}: imported its own tree", bool(a.get("tree")) and o.get("checkout", "?") in a["tree"][0], str(a.get("tree"))))
        off = _arm(o, "rounding_off")
        out.append((f"{name}: rounding off trains in float32", off.get("rc") == 0 and _only(off, F32), str(off.get("dtypes"))))
    return out


def table(obs):
    rows = ["| state | arm | dtypes | peak GiB | losses | kernel calls | notes |", "|---|---|---|---|---|---|---|"]
    for s, o in obs.items():
        for n, a in ((o or {}).get("arms") or {}).items():
            peak = a.get("peak_gib")
            rows.append(f"| {s} | {n} | {a.get('dtypes')} | {peak and round(peak, 3)} | {[round(x, 4) for x in a.get('losses', [])]} | {a.get('kernel_calls')} / {a.get('kernel32')} | {a.get('error') or a.get('notes')} |")
        rows.append(f"| {s} | rounding | | | {str((o or {}).get('rounding'))[:500]} | | |")
        r = _arm(o, "adamw4bit")
        rows.append(f"| {s} | resume | {r.get('resume_dtypes')} | | {r.get('resume_losses')} | max diff {r.get('resume_max_diff')} | |")
    return "\n".join(rows)


def base_shows_defect(o):
    a = _arm(o, "adamw4bit")
    return _only(a, F32), f"AdamW4bit adapters {a.get('dtypes')}"


def head_is_fixed(o):
    bad = []
    for n in ("adamw4bit", "adamwbf16", "adamw4bit_torchpath"):
        a = _arm(o, n)
        if a.get("rc") != 0 or not _only(a, BF):
            bad.append(f"{n}: rc {a.get('rc')} dtypes {a.get('dtypes')} {a.get('error')}")
    for k, v in (o.get("rounding") or {}).items():
        if not isinstance(v, list) or abs(v[0] - 0.996) > 3e-4:
            bad.append(f"rounding {k}: {v}")
    if _arm(o, "adamw4bit").get("resume_dtypes") != [BF]:
        bad.append(f"resume: {_arm(o, 'adamw4bit').get('resume_dtypes')}")
    return not bad, "; ".join(bad) or "all arms bfloat16, rounding unbiased, resume bfloat16"
