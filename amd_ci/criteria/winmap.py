"""sd.cpp --mmap on Windows with less memory than the weights (diagnostic; judged by hand)."""
TITLE = "sd.cpp --mmap on Windows, gfx1151 Vulkan"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def gates(obs): return [("the plain render works", any(r.get("name") == "plain" and r.get("ok") for r in (obs.get("base") or {}).get("runs", [])), str((obs.get("base") or {}).get("error", ""))[-600:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    b = obs.get("base") or {}; o = [f"RAM {b.get('ram')} weights {b.get('weights')}", "", "| run | ok | s | sampling | commit limit | ws limit | peak commit | peak resident | private | sha |", "|---|---|---|---|---|---|---|---|---|---|"]
    return "\n".join(o + ["| " + " | ".join(str(x) for x in (r["name"], r["ok"], r["s"], r["sampling"], r["limit"][0], r["limit"][1], r["peak_commit"], r["peak_ws"], r["peak_private"], r["sha"])) + " |" for r in b.get("runs", [])])
