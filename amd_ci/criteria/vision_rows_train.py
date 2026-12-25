"""Vision rows of the owner and of a managed account must format, collate and train on the GPU as on the base."""

import math

TITLE = "vision messages rows, formatted, collated and trained on gfx1151, base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
WHO = ("owner", "managed")


def problems(o):
    if not o or o.get("error") or o.get("_missing_output") or o.get("_parse_error"):
        return [str((o or {}).get("error") or "no usable observation")]
    out = [] if o.get("hip") and o.get("gpu") else ["not a ROCm torch on a visible GPU"]
    if not str(o.get("backend_file", "")).startswith(str(o.get("checkout"))):
        out.append(f"backend imported from {o.get('backend_file')}")
    for who in WHO:
        r = o.get(who) or {}
        losses = r.get("losses") or []
        if not r.get("formatted"):
            out.append(f"{who}: not formatted {r.get('errors')}")
        elif r.get("device") != "cuda" or not r.get("pixels"):
            out.append(f"{who}: no image reached the GPU")
        elif len(losses) < 5 or not all(math.isfinite(x) for x in losses) or losses[-1] >= losses[0]:
            out.append(f"{who}: losses {losses}")
    return out


def gates(obs):
    p = problems(obs.get("base") or {})
    return [("base formats and trains both accounts' rows on the GPU", not p, "; ".join(p) or "ok")]


def table(obs):
    rows = ["| state | account | losses | problems |", "|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        if o := obs.get(name):
            rows += [f"| {name} | {w} | {[round(x, 4) for x in (o.get(w) or {}).get('losses', [])]} | "
                     f"{'; '.join(problems(o)) or 'none'} |" for w in WHO]
    return "\n".join(rows)


def head_is_worse(base, head):
    p = problems(head)
    if p:
        return True, "; ".join(p)
    for w in WHO:
        a, b = base[w]["losses"], head[w]["losses"]
        if any(abs(x - y) > 0.02 * max(abs(x), 1e-6) for x, y in zip(a, b)):
            return True, f"{w}: losses moved {a} -> {b}"
    return False, "both accounts' rows train with the base's losses"
