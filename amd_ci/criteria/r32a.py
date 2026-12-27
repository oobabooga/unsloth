"""One engine, several text encoder files: prompt rows and clips on Vulkan."""
TITLE = "LTX prompt rows and clips by text encoder file"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; c = b.get("cells") or []
    return [("ran", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-400:]), ("programs and files", not b.get("kit_error"), str(b.get("kit_error"))[-300:]), ("Radeon used", any("Vulkan0" in str(x.get("compute_mb")) for x in c), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    b = obs.get("base") or {}; o = ["```"] + [str(x)[:300] for x in b.get("sum", [])] + ["```", "", "| cell | arm | size | s | passes s | decode s | same | PSNR | sound | error |", "|---|---|---|---|---|---|---|---|---|---|"]
    return "\n".join(o + [f"| {c['name']} | {c.get('te')} | {c['size']} | {c.get('s')} | {c.get('passes_s')} | {c.get('decode_s')} | {c.get('same')} | {c.get('psnr')} | {(c.get('sound') or {}).get('rms_db')} dB | {str(c.get('error') or '')[:120].replace('|', '/')} |" for c in b.get("cells") or []])
