#!/usr/bin/env python3
"""Criteria for probes/rocm714_probe.py: Studio diffusion on gfx1151, shipped Linux torch 2.11.0+rocm7.13.0 (P) vs
multi-arch 2.11.0+rocm7.14.1 (N1) / 2.11.0+rocm7.14.0 (N0), same tree, fresh process per arm, ABBA. Measurement only
(DIAGNOSTIC): gates prove each venv really ran its wheel and every timed arm rendered; the table carries the numbers."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: Studio diffusion, torch 2.11.0 rocm7.13.0 (pin) vs rocm7.14.x multi-arch (ABBA, SHARED-RUNNER TIMING: card may have a co-tenant)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu"]


def _head(obs: dict) -> dict:
    return obs.get("head") or {}


def gates(obs: dict) -> list:
    h = _head(obs)
    venvs = h.get("venvs") or {}
    arms = h.get("arms") or []
    wheel_ok = []
    for a in arms:
        if a.get("verdict") != "ok":
            continue
        want = "rocm7.13.0" if a["arm"] == "P" else (venvs.get(a["arm"]) or {}).get("tag", "?")
        wheel_ok.append(str(a.get("torch", "")).endswith(want))
    timed = [a for a in arms if a.get("round") in ("timed", "extra", "qvae")]
    return [
        ("venvs built (pin + every 7.14 tag imports its own torch, bf16 matmul ok)",
         bool(venvs) and all((v.get("torch") or {}).get("mm_ok") for v in venvs.values()),
         str({k: (v.get("torch") or {}).get("torch") for k, v in venvs.items()})),
        ("every arm ran the wheel its venv names", bool(wheel_ok) and all(wheel_ok), f"{sum(wheel_ok)}/{len(wheel_ok)}"),
        ("every timed arm rendered", bool(timed) and all(a.get("verdict") == "ok" for a in timed),
         str([(a.get("label"), a.get("verdict"), str(a.get("error"))[:160]) for a in timed if a.get("verdict") != "ok"])[:600]),
    ]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only"


def _med(v):
    return round(st.median(v), 3) if v else None


def table(obs: dict) -> str:
    h = _head(obs)
    L = [f"family {h.get('family')} {h.get('fam')}", "", "| venv | torch | hip | triton |", "|---|---|---|---|"]
    for k, v in (h.get("venvs") or {}).items():
        t = v.get("torch") or {}
        L.append(f"| {k} | {t.get('torch')} | {t.get('hip')} | {t.get('triton')} |")
    L += ["", "per gen (gen 1 = first render; Studio's deferred compile engages from gen 3, in the background)", "",
          "| # | round | kind | arm | variant | attn | load s | first s | repeat s | steady ms/step | peak alloc GiB | PSNR vs pin | err lines |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    per: dict = {}
    for a in h.get("arms") or []:
        g = a.get("gens") or []
        first = [x["s_per_image"] for x in g if x["gen"] == 1]
        rep = [x["s_per_image"] for x in g if x["gen"] >= 2]
        stp = [x.get("steady_ms_from2") for x in g if x["gen"] >= 2 and x.get("steady_ms_from2")]
        L.append(f"| {a['i']} | {a.get('round')} | {a.get('kind')} | {a['arm']} | {a.get('variant')} | "
                 f"{(a.get('status') or {}).get('attention_backend')} | {a.get('load_s')} | "
                 f"{first} | {rep} | {stp} | {[x.get('peak_alloc_gib') for x in g]} | "
                 f"{[x.get('psnr_vs_pin') for x in g]} | {len(a.get('err_lines') or [])} |")
        if a.get("round") == "warmup" or a.get("verdict") != "ok":
            continue
        key = f"{a.get('kind')}:{a['arm']}{':' + a['variant'] if a.get('variant') else ''}"
        d = per.setdefault(key, {"load": [], "first": [], "rep": [], "step": []})
        d["load"].append(a.get("load_s"))
        d["first"] += first
        d["rep"] += rep
        d["step"] += stp
    L += ["", "| key | n arms | median load s | median first s | median repeat s (min..max) | median ms/step |",
          "|---|---|---|---|---|---|"]
    for k, d in per.items():
        L.append(f"| {k} | {len(d['load'])} | {_med([x for x in d['load'] if x is not None])} | {_med(d['first'])} | "
                 f"{_med(d['rep'])} ({min(d['rep'], default = None)}..{max(d['rep'], default = None)}) | {_med(d['step'])} |")
    return "\n".join(L)
