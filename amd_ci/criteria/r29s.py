"""Informational: ggml Vulkan attention variant, compiled by this driver."""
TITLE = "ggml Vulkan attention variant"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; s = b.get("sum", [])
    return [("ran", "VERDICT ran" in s and not b.get("error"), str(b.get("error"))[-300:]),
            ("Radeon used in every arm", bool([x for x in s if x.startswith("ARM ")]) and all("RADV" in x or "AMD" in x for x in s if x.startswith("ARM ")), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(str(x) for x in (obs.get("base") or {}).get("sum", []))
