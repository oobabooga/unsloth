"""Tiled VAE decode with shared normalisation (diagnostic; judged by hand)."""
TITLE = "Tiled VAE decode, base against shared normalisation"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def _r(obs): return (obs.get("base") or {}).get("runs", [])
def gates(obs): return [("every run rendered on Vulkan", bool(_r(obs)) and all(r["rc"] == 0 and r["vulkan"] for r in _r(obs)), str([(r["m"], r["tag"], r["rc"]) for r in _r(obs) if r["rc"]])[:900])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(["| run | arm | decode s | tiles | rss | sha |", "|---|---|---|---|---|---|"] + [f"| {r['m']} {r['dev']} {r['pic']} {r['tag']} | {r['arm']} | {r['decode']} | {r['tiles']} | {r['rss_mb']} | {r['sha']} |" for r in _r(obs)])
