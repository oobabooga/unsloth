"""One request against four on one card (diagnostic; the bar is applied by hand)."""
TITLE = "sd.cpp: four pictures in one request against four requests, gfx1151"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def gates(obs): return [("the run left its summary", 4 == sum(x.startswith("R19N SUM") for x in (obs.get("base") or {}).get("runs", [])), str((obs.get("base") or {}).get("tail"))[-900:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join("- " + x[:900] for x in (obs.get("base") or {}).get("runs", []))
