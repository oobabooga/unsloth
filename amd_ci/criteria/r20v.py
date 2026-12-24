#!/usr/bin/env python3
"""Criteria for probes/r20v_probe.py: a table of the denoiser's peak per number of input pictures; on the 8 and 16 GB arms main refuses three pictures and the change renders them."""
TITLE = "Qwen-Image-Edit: memory of a second and third input picture, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]
def _runs(obs): return {x["arm"]: x.get("steps") or {} for x in (obs.get("head") or {}).get("runs") or []}
def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); m = [k for k in ("M8", "M12", "M16") if k in q]
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("main refuses three pictures", all("needs about" in (q[k].get("three") or {}).get("error", "") for k in m), str({k: (q[k].get("three") or {}).get("error") for k in m})[:600]), ("main fails after an out-of-memory render", "XM" not in q or "out of memory" in (q["XM"].get("next") or {}).get("error", ""), str((q.get("XM") or {}).get("next"))[:300]), ("metered", any("meter" in v for s in q.values() for v in s.values()), "")]
def head_is_worse(base, head):
    q = _runs({"head": head}); why = [f"{k} {n}: {(q[k].get(n) or {}).get('error', 'no result')[:200]}" for k in q if k[0] == "P" and k != "PIC" for n in ("one", "two", "three") if not (q[k].get(n) or {}).get("px") and not (k == "P12" and n == "three" and "Set Memory to Low VRAM" in (q[k].get(n) or {}).get("error", ""))]
    why += [f"XP {n}: {(q['XP'].get(n) or {}).get('error', 'no result')[:200]}" for n in ("one", "next", "next_again") if "XP" in q and not (q["XP"].get(n) or {}).get("px")]
    return bool(why), "; ".join(why) or "every edit of the change ran"
def table(obs):
    rows = ["| arm | step | s | denoise | text | VAE encode | VAE decode | other | calls | result |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in _runs(obs).items():
        for n, v in s.items():
            m = (v.get("meter") or [{}])[-1]; u = m.get("above_start_mib") or {}
            rows.append(f"| {k} | {n} | {v.get('s')} | " + " | ".join(str(u.get(c, "")) for c in ("denoise", "text", "vae_encode", "vae_decode", "other")) + f" | {(m.get('calls') or {}).get('denoise', '')} | {(v.get('error') or v.get('px') or v.get('offload_policy') or v.get('skipped') or '')[:150].replace('|', '/')} |")
    return "\n".join(rows)
