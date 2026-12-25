#!/usr/bin/env python3
"""Judge gc_freeze_probe.py: no model may stay alive after its unload at the head, as at the base."""
TITLE = "Models are freed after Studio froze its start-up objects, base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def _nb(o):
    return next((o[k] for k in ("nb_base", "nb_fixed") if k in (o or {})), {})


def _last(o):
    rows = _nb(o).get("rows") or []
    return rows[-1] if rows else {}


def _img(o):
    return ((((o or {}).get("soak") or {}).get("phases") or {}).get("image_cycles") or {}).get("rows") or []


def problems(o):
    out = []
    r, img = _last(o), _img(o)
    if not r:
        out.append("notebook flow gave no rows")
    elif r["models_never_freed"] or r["weights_never_freed"]:
        out.append(f"{r['models_never_freed']} of {r['load']} models never freed ({r['gpu_mb']} MB on the GPU)")
    if not img:
        out.append("image soak gave no rows")
    elif img[-1].get("live_weights_mb"):
        out.append(f"{img[-1]['live_weights_mb']} MB of image weights alive after unload {img[-1]['cycle']}")
    if img and len({x["freeze"] for x in img}) and max(x["freeze"] for x in img) > img[0]["freeze"]:
        out.append("more objects were frozen while models came and went")
    return out


def gates(states):
    b = states.get("base") or {}
    return [("the base ran both parts", bool(_last(b)) and bool(_img(b)), str(problems(b))),
            ("the base frees every model", not problems(b), str(problems(b))),
            ("the head froze its start-up objects in the server", ((((states.get("head") or {}).get("soak") or {}).get("phases") or {}).get("boot") or {}).get("freeze", 0) > 100000, "freeze count at boot")]


def head_is_worse(base, head):
    p = problems(head)
    return bool(p), "head: " + ("; ".join(p) or "every model was freed, nothing more was frozen")


def state_is_fixed(name, obs):
    p = problems(obs)
    return not p, "; ".join(p)


def table(states):
    rows = [["state", "models loaded in the notebook flow", "never freed", "GPU MB left", "image loads", "image MB alive after the last unload", "server RSS MB first/last", "frozen first/last"]]
    for n, o in states.items():
        for key in ("nb_base", "nb_fixed", "nb_submitted"):
            if key in (o or {}):
                r = ((o[key].get("rows") or [{}])[-1])
                img = _img(o) if key != "nb_submitted" else []
                rows.append([f"{n} ({key[3:]})", r.get("load"), r.get("models_never_freed"), r.get("gpu_mb"), len(img), img[-1].get("live_weights_mb") if img else "-", f"{img[0]['rss_mb']}/{img[-1]['rss_mb']}" if img else "-", f"{img[0]['freeze']}/{img[-1]['freeze']}" if img else "-"])
    lines = ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join([lines[0], "|" + "---|" * len(rows[0])] + lines[1:])
