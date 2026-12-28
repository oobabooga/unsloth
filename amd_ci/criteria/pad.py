"""A prompt padded on the left: does the text encoder stay finite with flash attention on ROCm, before and after the repair?"""
TITLE = "Text encoder with a prompt padded on the left"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; r = b.get("runs") or {}
    return [("ran", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-400:]), ("Radeon used", any("ROCm" in l or "HIP" in l for x in r.values() for l in x.get("lines", [])), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(["```"] + [str(x)[:500] for x in (obs.get("base") or {}).get("sum", [])] + ["```"])
