"""Informational: sd.cpp Vulkan builds side by side (no pass / fail on speed)."""
TITLE = "sd.cpp Vulkan on gfx1151 Linux: Studio's pinned build vs upstream master-1282 (attention kernel on / off) vs ROCm"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]


def gates(obs):
    return [(f"{n}: every cell rendered", bool((obs.get(n) or {}).get("runs")), str([(r["cell"], r["arm"], r["rc"]) for r in (obs.get(n) or {}).get("runs", [])])[:300])
            for n in ("base", "head")]


def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"


def table(obs):
    out = ["| state | cell | arm | rc | wall s | s/step | te s | vae s | GPU peak MiB | PSNR vs S |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in ("base", "head"):
        for r in (obs.get(n) or {}).get("runs", []):
            out.append("| " + " | ".join(str(x) for x in (n, r["cell"], r["arm"], r["rc"], r["wall_s"], r.get("s_per_step"), r["te_s"], r["vae_s"], r["gpu_peak_mib"], r.get("psnr_vs_S"))) + " |")
    return "\n".join(out)
