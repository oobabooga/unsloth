#!/usr/bin/env python3
"""Criteria for probes/r22e_probe.py: main refuses two pictures at 8 / 12 GB and three at 16 GB, the change renders them with the same latents."""
TITLE = "Qwen-Image-2.1: edits with several input pictures on small cards, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]
def _runs(obs): return {x["arm"]: x.get("steps") or {} for x in (obs.get("head") or {}).get("runs") or []}
REFUSED = {"M8": "2", "M12": "2", "M16": "3", "MQ12": "2"}
WANT = {"P8": ("1",), "P12": ("1", "2", "3", "1_again", "2_cfg", "2_x2", "2_again", "1_again_again"), "P16": ("2", "3", "4"), "PQ12": ("1", "2", "1_again"), "P0": ("1", "2")}
def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); bad = {k: (q[k].get(n) or {}).get("error") for k, n in REFUSED.items() if k in q and "needs about" not in ((q[k].get(n) or {}).get("error") or "")}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("main refuses", not bad, str(bad)[:600])]
def head_is_worse(base, head):
    q = _runs({"head": head}); why = [f"{k} {n}: {(q[k].get(n) or {}).get('error', 'no result')[:200]}" for k in q for n in WANT.get(k, ()) if not (q[k].get(n) or {}).get("px")]
    return bool(why), "; ".join(why) or "every edit of the change ran"
def table(obs):
    rows = ["| arm | step | s | denoise peak | text | VAE encode | VAE decode | step s (median) | store | held between steps | latents | result |", "|" + "---|" * 12]
    for k, s in _runs(obs).items():
        for n, v in s.items():
            m = (v.get("meter") or [{}])[-1]; u = m.get("above_start_mib") or {}; t = m.get("ticks") or []; d = sorted(b[0] - a[0] for a, b in zip(t[1:], t[2:])); last = t[-1] if t else [0, 0, "", ""]
            rows.append(f"| {k} | {n} | {v.get('s')} | " + " | ".join(str(u.get(c, "")) for c in ("denoise", "text", "vae_encode", "vae_decode")) + f" | {round(d[len(d) // 2], 2) if d else ''} | {last[2]} {last[3]} | {last[1] - m.get('at_start_mib', 0)} | {','.join(m.get('latents') or [])} | {str(v.get('error') or v.get('px') or v.get('offload_policy'))[:200]} |")
    return "\n".join(rows)
