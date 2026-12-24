#!/usr/bin/env python3
"""Criteria for probes/r21x_probe.py: every clip of main reached the denoiser; the numbers are judged by hand."""
TITLE = "MiniMax-H3 From references on gfx1151: denoiser memory per row"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def _clips(h): return [(x["arm"], k) for x in (h or {}).get("runs") or [] for k in x["clips"]]


def gates(obs):
    h = obs.get("head") or {}; return [("five clips of main reached the denoiser", len([1 for n, k in _clips(h) if n == "main" and k.get("forwards")]) == 5, str([(n, k["name"], k.get("error")) for n, k in _clips(h)])[:600])]


def head_is_worse(base, head): return False, "numbers only"


def table(obs):
    L = ["| arm | clip | rows | peak minus before, GB | kB per row | step s | error |", "|---|---|---|---|---|---|---|"]
    return "\n".join(L + [f"| {n} | {k['name']} | {f['rows']} | {(f['peak'] - f['before']) / 1e9:.2f} | {f.get('kb_per_row')} | {f.get('s')} | {(k.get('error') or '')[:120]} |" for n, k in _clips(obs.get("head")) for f in k.get("forwards") or []])
