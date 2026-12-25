"""Models loaded in 8-bit and 4-bit save on both Transformers versions: main cannot write the settings, the change can."""
TITLE = "gfx1151 Linux: save a model loaded in 8-bit"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia"]
def runs(o): return (o or {}).get("runs") or []
def fails(o): return {(x["tf"], " ".join(f.split()[1:4]), f) for x in runs(o) for f in x.get("fail", [])}
def json_fails(o): return sorted(f"{tf}: {f}" for tf, _, f in fails(o) if "JSON" in f)
def key(f): return (f[0], f[2].split("Error")[0].rsplit(" ", 1)[0])
def gates(obs):
    out = []
    for s in ("base", "head"):
        r = runs(obs.get(s)); out.append((f"{s}: both versions ran to the end", len(r) == 2 and all(x.get("rc") == 0 and len(x.get("ok", [])) + len(x.get("fail", [])) >= 25 for x in r), str([(x.get("tf"), x.get("rc"), len(x.get("ok", [])), len(x.get("fail", []))) for x in r])))
    return out
def base_shows_defect(o): return bool(json_fails(o)), f"main: {json_fails(o)}"
def new(base, head): return sorted(f[2] for f in fails(head) if key(f) not in {key(g) for g in fails(base)})
def head_is_fixed(o): return not json_fails(o), f"with the change: JSON {json_fails(o)}; other failures {sorted(f[2] for f in fails(o))}"
def table(obs): return "New failures of the change: " + str(new(obs.get("base"), obs.get("head"))) + "\n"
