"""Spoken lines of MiniMax-H3 GGUF clips on Vulkan: same engine, two ways to read the prompt."""
TITLE = "MiniMax-H3 clips with speech on Vulkan, two ways to read the prompt"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []
def gates(obs):
    b = obs.get("base") or {}; c = b.get("clips") or []
    return [("ran to the end", bool(b.get("done")) and not b.get("error"), str(b.get("error"))[-400:]), ("token ids of both arms", bool(b.get("ids_ok")), str(b.get("ids"))[:400]), ("every clip", bool(c) and not any(x.get("error") for x in c), str([(x["name"], x["error"][:120]) for x in c if x.get("error")])[:500]), ("Radeon used", bool(c) and all(x.get("vulkan") for x in c), "")]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs):
    b = obs.get("base") or {}; o = ["```"] + [str(x)[:300] for x in b.get("sum", [])] + ["```", "", "| clip | arm | s | sampling s | tokens | marks | sound | level | error |", "|---|---|---|---|---|---|---|---|---|"]
    return "\n".join(o + [f"| {c['name']} | {c['arm']} | {c.get('s')} | {c.get('sample_s')} | {c.get('tokens')} | {c.get('marks')} | {c.get('sound_s')} s | {c.get('rms_db')} dB | {str(c.get('error') or '')[:120].replace('|', '/')} |" for c in b.get("clips") or []])
