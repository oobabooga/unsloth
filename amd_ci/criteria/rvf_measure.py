#!/usr/bin/env python3
"""Criteria for probes/rvf_probe.py: ROCm fused VAE norm candidates on gfx1151. Arms differ inside the head step, so
nothing is judged between states: gates prove each item ran on gfx1151, the fused decode arms really ran the kernels
(engagement count > 0) and every arm finished; KEEP / KILL is read from the table."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: ROCm fused VAE norm + SiLU candidates (per-op micro, VAE decode stock vs fused)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows"]


def _ok(r):
    return r and not r.get("error") and r.get("rc") == 0 and not r.get("missing")


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    arch = (h.get("env") or {}).get("arch") or ""
    out = [("gfx1151", arch.startswith("gfx1151"), arch)]
    for item in ((h.get("args") or {}).get("items") or "").split(","):
        r = h.get(item)
        if item.startswith("micro_"):
            shapes = (r or {}).get("shapes") or {}
            n_ok = sum(1 for s in shapes.values() if "time" in s)
            out.append((f"{item} shapes timed", bool(_ok(r)) and n_ok == len(shapes) and n_ok > 0, f"{n_ok}/{len(shapes)}"))
        elif item.startswith("dec_"):
            arms = (r or {}).get("arms") or []
            good = [x for x in arms if _ok(x)]
            fused = [x for x in good if x.get("arm") == "fused"]
            engaged = all(sum(v for k, v in (x.get("counts_per_decode") or {}).items() if k != "fallback") > 0
                          for x in fused) and bool(fused)
            out.append((f"{item} arms ok", len(good) == len(arms) and len(arms) >= 8, f"{len(good)}/{len(arms)}"))
            out.append((f"{item} fused kernels ran", engaged, str([x.get("counts_per_decode") for x in fused])))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (arms differ inside the head step)"


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')}", f"item seconds {h.get('item_s')}", ""]
    for item in ("micro_rms", "micro_gn"):
        r = h.get(item) or {}
        L.append(f"## {item} studio_runtime_ok={r.get('studio_runtime_ok')} err={str(r.get('studio_error'))[-300:]}")
        for name, s in (r.get("shapes") or {}).items():
            if "time" not in s:
                L.append(f"{name}: ERROR {str(s.get('error'))[-400:]}")
                continue
            e = s["time"]["eager"]["med_ms"]
            parts = []
            for k, t in s["time"].items():
                acc = s["acc"].get(k, {})
                parts.append(f"{k} {t['med_ms']:.3f}ms x{e / t['med_ms']:.2f} relL2 {acc.get('rel_l2', 0):.2e}")
            L.append(f"{name}: " + " | ".join(parts))
    for item in ("dec_q21", "dec_qwen", "dec_zimage"):
        r = h.get(item)
        if not r:
            continue
        L.append(f"## {item}")
        by: dict = {}
        for x in r.get("arms") or []:
            if x.get("arm") in ("stock", "fused", "fp32") and x.get("med_ms"):
                by.setdefault(x["arm"], []).append(x["med_ms"])
            if x.get("error"):
                L.append(f"{x.get('arm')} {x.get('tag')} ERROR {x['error'][-600:]}")
        for k, v in by.items():
            L.append(f"{k}: med {st.median(v):.1f} ms per-round {[round(y, 1) for y in v]}")
        if by.get("stock") and by.get("fused"):
            L.append(f"speedup {st.median(by['stock']) / st.median(by['fused']):.3f}x")
        L.append(f"psnr {r.get('psnr')}")
    return "\n".join(L)
