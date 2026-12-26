"""Criteria: where Vulkan finds no GPU, main runs audio on the CPU; the PR runs it on the card through llama.cpp's ROCm."""
TITLE = "audio.cpp on an AMD Linux host without a Vulkan driver"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def _works(o):
    r = o.get("runs") or {}
    return (r.get("kokoro") or {}).get("status") == 200 and (r.get("words_right") or 0) >= 0.9


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s}: probe ran to its end", o.get("_probe_rc") == 0 and "runs" in o, f"rc {o.get('_probe_rc')}"))
        out.append((f"{s}: llama.cpp is the ROCm package", "rocm" in str((o.get("llama") or {}).get("asset")), str(o.get("llama"))[:200]))
        out.append((f"{s}: speech is right", _works(o), str((o.get("runs") or {}).get("heard"))[:160]))
    return out


def base_shows_defect(o):
    return (o.get("first") or {}).get("accelerator") == "cpu" and o.get("studio_picks") == "cpu", f"main: {o.get('first')}, Studio picks {o.get('studio_picks')}"


def head_is_fixed(o):
    ok = (o.get("first") or {}).get("accelerator") == "hip" and o.get("studio_picks") == "hip" and "ROCm:0" in str(o.get("devices")) and (o.get("again") or {}) == (o.get("first") or {}) and _works(o)
    return ok, f"{o.get('first')}, Studio picks {o.get('studio_picks')}, again {o.get('again')}"


def table(obs):
    rows = ["| state | installed | Studio picks | Kokoro s | ACE-Step 10 s song | words right |", "|---|---|---|---|---|---|"]
    for s in ("base", "head", "merge"):
        o = obs.get(s) or {}; r = o.get("runs") or {}
        rows.append(f"| {s} | {(o.get('first') or {}).get('asset')} | {o.get('studio_picks')} | {(r.get('kokoro') or {}).get('seconds')} | {(r.get('ace_step') or {}).get('seconds') or (r.get('ace_step') or {}).get('error')} | {r.get('words_right')} |")
    return "\n".join(rows)
