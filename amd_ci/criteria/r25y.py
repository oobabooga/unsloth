"""Main keeps prompt and decode on the processor; the change moves both to the card and an image gets at least 20% shorter at 1024 px."""
from statistics import median
TITLE = "Windows, CPU PyTorch, Radeon through Vulkan: prompt and decode on the card"
MODE = "differential"
NEEDS = []
def _sv(o): return (o or {}).get("servers") or []
def _on_cpu(z): return all(any(f in c for c in z.get("cmd") or []) for f in ("--clip-on-cpu", "--vae-on-cpu"))
def _s(o, arm, size): return [p["s"] for z in _sv(o) if z["arm"] == arm for p in z["pics"] if p["size"] == size and p["i"] > 0]
def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    return [("base ran", bool(_sv(b)) and not b.get("error") and not any(z.get("error") for z in _sv(b)), str(b.get("error") or [z.get("error") for z in _sv(b)])[-600:]),
            ("head ran", bool(_sv(h)) and not h.get("error"), str(h.get("error"))[-600:]),
            ("CPU PyTorch, Vulkan engine", "cuda/hip False" in str(b.get("versions")) and all(z.get("device") == "vulkan" for z in _sv(b) + _sv(h)), str([(z["arm"], z.get("engine"), z.get("device")) for z in _sv(b) + _sv(h)]))]
def base_shows_defect(b): z = _sv(b); return bool(z) and all(_on_cpu(x) for x in z), "engine started with --clip-on-cpu --vae-on-cpu"
def head_is_fixed(h):
    on, off = _s(h, "on", 1024), _s(h, "off", 1024)
    bad = [z["arm"] for z in _sv(h) if z.get("error") or z.get("lost")]; r = median(on) / median(off) if on and off else 9
    return not bad and r <= 0.8 and not any(_on_cpu(z) for z in _sv(h) if z["arm"] == "on"), f"1024 px on/off {r:.3f}, failed {bad}"
def table(obs):
    rows = ["| state | arm | load s | 512 px | 1024 px | lowest free RAM GiB | engine RSS GiB | flags |", "|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        for z in _sv(obs.get(st)):
            c = (z.get("cmd") or [[]])[-1]; f = " ".join(c[i] + (" " + c[i + 1] if x == "--vae-tile-size" else "") for i, x in enumerate(c) if x in ("--clip-on-cpu", "--vae-on-cpu", "--offload-to-cpu", "--vae-tiling", "--vae-tile-size", "--mmap"))
            rows.append(f"| {st} | {z['arm']} | {z.get('load_s')} | {[p['s'] for p in z['pics'] if p['size'] == 512]} | {[p['s'] for p in z['pics'] if p['size'] == 1024]} | {z.get('low_free_gib')} | {z.get('peak_rss_gib')} | {f} |")
    h = obs.get("head") or {}
    return "\n".join(rows) + f"\n\nplan: {h.get('plan') or h.get('plan_error')}\n\nlpips [LPIPS, max, mean]: {h.get('lpips') or h.get('lpips_error')}"
