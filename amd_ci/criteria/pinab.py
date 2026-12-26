"""Studio's sd.cpp pin, old against new, on gfx1151 Vulkan (diagnostic; the bar is applied by hand)."""
TITLE = "Studio sd.cpp pin on gfx1151 Vulkan, old against new"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def gates(obs): return [("every run rendered", bool((obs.get("base") or {}).get("runs")) and not any("error" in r for r in obs["base"]["runs"]), str([(r.get("cell"), r.get("tag"), r.get("arm"), str(r.get("error", ""))[-160:]) for r in (obs.get("base") or {}).get("runs", [])])[:900])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    o = ["| cell | run | arm | load s | pictures s | sampling s | decode s | peak | sha |", "|---|---|---|---|---|---|---|---|---|"]
    for r in (obs.get("base") or {}).get("runs", []):
        g = r.get("gens", []); o.append("| " + " | ".join(str(x) for x in (r["cell"], r["tag"], r["arm"], r.get("load_s"), [x["wall_s"] for x in g], [x["sampling_s"] for x in g], [x["decode_s"] for x in g], r.get("peak"), [x["sha"][:8] for x in g])) + " |")
    return "\n".join(o) + "\n\n" + str((obs.get("base") or {}).get("psnr"))
