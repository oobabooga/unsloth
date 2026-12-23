"""Studio's image engine with less memory than its weights (diagnostic; judged by hand)."""
TITLE = "Studio, FLUX.3 klein on Vulkan with less memory than its weights"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def _r(obs): return (obs.get("base") or {}).get("runs", [])
def gates(obs): return [("both sides render without a limit", all(any(r.get("arm") == a and r.get("gens") and "error" not in r for r in _r(obs) if r["cell"] == "free") for a in "AB"), str([str(r.get("error", ""))[-200:] for r in _r(obs)])[:900])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(["| run | arm | tag | mmap | s | peak | sha | error |", "|---|---|---|---|---|---|---|---|"] + [f"| {r['cell']} | {r['arm']} | {r['tag']} | {str(r.get('argv')).count('--mmap')} | {[g['wall_s'] for g in r.get('gens', [])]} | {r.get('peak')} | {[g['sha'][:8] for g in r.get('gens', [])]} | {str(r.get('error', ''))[-160:]} |".replace("\n", " ") for r in _r(obs)])
