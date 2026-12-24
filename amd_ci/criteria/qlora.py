"""Qwen-Image GGUF with a LoRA on the sd.cpp Vulkan build on gfx1151 (diagnostic; the bar is applied by hand)."""
TITLE = "Qwen-Image GGUF + LoRA, Vulkan, on gfx1151"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def gates(obs): return [("the runs left results", bool((obs.get("base") or {}).get("runs")), str([(r.get("cell"), r.get("rc"), str(r.get("error", ""))[-160:]) for r in (obs.get("base") or {}).get("runs", [])])[:900])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join("- " + str({k: v for k, v in r.items() if k != "error"})[:700] for r in (obs.get("base") or {}).get("runs", []))
