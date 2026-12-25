"""Models loaded in 4-bit and 8-bit save on both Transformers versions."""
TITLE = "gfx1151 Linux: save a model loaded in 8-bit"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia"]
def runs(o): return (o or {}).get("runs") or []
def gates(obs):
    r = runs(obs.get("head"))
    return [("both versions ran", len(r) >= 2 and all(len(x.get("ok", [])) + len(x.get("fail", [])) >= 20 for x in r), str([(x.get("tf"), len(x.get("ok", [])), len(x.get("fail", []))) for x in r]))]
def head_is_worse(base, head):
    bad = [f for x in runs(head) for f in x.get("fail", []) if "JSON" in f]
    return bool(bad), f"head still fails: {bad}" if bad else f"base JSON failures: {[f for x in runs(base) for f in x.get('fail', []) if 'JSON' in f]}"
