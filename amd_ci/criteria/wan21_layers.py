from __future__ import annotations

import json

TITLE = "Wan 2.1 decode layer by layer on gfx1151"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def gates(obs):
    return [(f"{n}: layers measured", bool((obs.get(n) or {}).get("layers")), str((obs.get(n) or {}).get("errors"))[:900]) for n in ("base", "head")]


def table(obs):
    r = []
    for n in ("base", "head"):
        o = obs.get(n) or {}
        r += [f"### {n}", "", f"fp32 again {o.get('fp32_repeat_psnr')}, fp32 against the clip {o.get('fp32_vs_clip')}, latent {o.get('latent')}", ""]
        r += [f"- {d}" for d in o.get("decodes") or []]
        for x in o.get("layers") or []:
            r += ["", f"{x['arm']}: {x['calls']} calls, {x['bad']} bad, psnr {x['psnr']}"]
            r += ["- " + json.dumps(b) for b in x["first_bad"]] or ["- worst " + json.dumps(x["worst"][:2])]
        r.append("")
    return "\n".join(r)


def state_is_fixed(name, o):
    return True, "not measured there"


def head_is_worse(base, head):
    bad = [x["arm"] for x in head.get("layers") or [] if x["bad"]]
    return bool(bad), f"bad layers in {bad}" if bad else "every layer near fp32"
