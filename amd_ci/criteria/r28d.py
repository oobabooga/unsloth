"""MiniMax-H3 GGUF video beside a CPU-only PyTorch on gfx1151, main against the change (diagnostic; the bar is applied by hand)."""
TITLE = "Studio MiniMax-H3 GGUF video with a CPU-only PyTorch on gfx1151"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]


def _bad(obs):
    runs = (obs.get("base") or {}).get("runs", [])
    return [(x.get("server"), str(x.get("error", ""))[-200:], [(y["step"], str(y["error"])[-200:]) for y in x.get("steps", []) if y.get("error")]) for x in runs if x.get("error") or any(y.get("error") for y in x.get("steps", []))]


def gates(obs): return [("every step ran", bool((obs.get("base") or {}).get("runs")) and not _bad(obs), str(_bad(obs))[:900])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"


def table(obs):
    o = ["| server | step | device | s | sampling s | decode s | card busy % | lowest free RAM MB | chat |", "|---|---|---|---|---|---|---|---|---|"]
    for x in (obs.get("base") or {}).get("runs", []):
        for y in x.get("steps", []):
            o.append("| " + " | ".join(str(v) for v in (x["server"], y["step"], (y.get("status") or {}).get("device"), y.get("s"), y.get("sampling_s"), y.get("decode_s"), y.get("gpu_busy_mean"), y.get("lowest_free_ram_mb"), (y.get("chat") or {}).get("active_model"))) + " |")
    return "\n".join(o)
