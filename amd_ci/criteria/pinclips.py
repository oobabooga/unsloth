"""Base and head engine as two builds: clips and one picture on Vulkan."""
TITLE = "video decode on Vulkan, base against head"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; c = b.get("cells") or []
    return [("ran", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-400:]), ("programs and files", not b.get("kit_error"), str(b.get("kit_error"))[-300:]), ("two different engines", bool(b.get("differ")), ""), ("Radeon used", any("Vulkan0" in str(x.get("compute_mb")) for x in c), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    b = obs.get("base") or {}; o = ["```"] + [str(x)[:300] for x in b.get("sum", [])] + ["```", "", "| cell | arm | size | s | prompt s | prompt | decode s | memory MiB | same | PSNR | sha | error |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    return "\n".join(o + [f"| {c['name']} | {c.get('arm')} | {c['size']} | {c.get('s')} | {c.get('prompt_s')} | {c.get('prompt_cache')} | {c.get('decode_s')} | {c.get('gtt_peak')} | {c.get('same')} | {c.get('psnr')} | {c.get('sha')} | {str(c.get('error') or '')[:120].replace('|', '/')} |" for c in b.get("cells") or []])
