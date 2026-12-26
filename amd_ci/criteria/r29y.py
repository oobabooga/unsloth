"""Informational: 3D convolution designs of the video decoders on Vulkan, and real clips decoded in one piece."""
TITLE = "video decoder convolutions on Vulkan"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; s = b.get("sum", [])
    return [("test programs built", not b.get("kit_error"), str(b.get("kit_error"))[-300:]), ("ran", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-400:]), ("Radeon used", (any("AMD" in x or "RADV" in x or "Radeon" in x for x in s) or any("Vulkan0" in str(c.get("compute_mb")) for c in b.get("cells") or [])), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    b = obs.get("base") or {}; o = ["```"] + [str(x)[:400] for x in b.get("sum", [])] + ["```"]
    if b.get("cells"): o += ["", "| cell | size | s | decode s | GTT MiB | result |", "|---|---|---|---|---|---|"] + [f"| {c['name']} | {c['size']} | {c.get('s')} | {c.get('decode_s')} | {c.get('gtt_peak')} | {str(c.get('error') or {k: c.get(k) for k in ('frames', 'psnr', 'same')})[:200].replace('|', '/')} |" for c in b["cells"]]
    return "\n".join(o)
