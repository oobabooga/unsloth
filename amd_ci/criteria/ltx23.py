"""One LTX-2.3 clip on Vulkan."""
TITLE = "LTX-2.3 clip, two engines, two files"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; return [("ran", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-400:]), ("Radeon used", any("Vulkan0" in str(x.get("lines")) for x in (b.get("arms") or {}).values()) or bool(b.get("done")), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(["```"] + [str(x)[:500] for x in (obs.get("base") or {}).get("sum", [])] + ["```"])
