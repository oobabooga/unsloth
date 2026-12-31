"""Distance to 32-bit weights and maths: not compiled, middle of the switch, compiled."""
TITLE = "Which picture of a load is nearest to 32 bits, gfx1151"
MODE = "regression"
NEEDS = []
KINDS = ("refden", "off", "eager", "middle", "compiled")
def _p(o): return (o or {}).get("pictures") or {}
def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}; c = o.get("checks") or {}; out.append((f"{s}: ran to the end without an error", bool(o.get("done")) and not o.get("error") and not o.get("errors"), str(o.get("error") or o.get("errors"))[-800:]))
        n = [v for k, v in c.items() if k.startswith("noise_same")]; out.append((f"{s}: the same noise in 16 and 32 bits", bool(n) and all(n), str(n))); out.append((f"{s}: picture 1 of a load is the not compiled one", bool(c.get("gen1_is_eager")), str(c.get("gen1_is_eager"))))
        bad = [k for k, x in _p(o).items() if k.split("_")[0] in ("eager", "middle", "compiled") and x["state"] != k.split("_")[0]] + [k for k, x in (o.get("forced") or {}).items() if x["state"] != k.split("_")[0] or not x["ins_same"]]; out.append((f"{s}: each picture ran in its state", not bad, str(bad)))
    return out
def _mean(o, kind, r, f): v = [x[r][f] for k, x in _p(o).items() if k.startswith(kind + "_") and x.get(r)]; return sum(v) / len(v) if v else None
def head_is_worse(base, head):
    say = lambda o: ", ".join(f"{k} {(_mean(o, k, 'ref32', 'mean') or 0):.2f}" for k in KINDS)
    return False, f"mean distance to 32 bits of 255. SDXL: {say(base)}. klein: {say(head)}"
def table(obs):
    rows = ["| model | picture | state | s | to all in 32 bits: mean, over 8, PSNR, latents | to the denoiser in 32 bits |", "|---|---|---|---|---|---|"]; f = lambda q: f"{q['mean']}, {q['over8']}, {q['psnr']}, {q['latents']}" if q else "-"
    for m, s in (("SDXL", "base"), ("klein", "head")):
        o = obs.get(s) or {}; rows += [f"| {m} | {k} | {x['state']} | {x['s']} | {f(x.get('ref32'))} | {f(x.get('refden'))} |" for k, x in _p(o).items()]
        rows += [f"| {m} | forced {k} | {x['state']} | - | one step alone: mean {x['mean']}; first, middle, last {x['steps'][0]}, {x['steps'][len(x['steps']) // 2]}, {x['steps'][-1]} | decoder {x['decoder']} |" for k, x in (o.get("forced") or {}).items()]; rows.append(f"| {m} | checks | | | {o.get('checks')} | |")
    return "\n".join(rows)
