#!/usr/bin/env python3
"""Criteria for probes/r21w_probe.py: a decode that main cannot finish on a small card comes out, the ones it finishes stay the same."""
TITLE = "Image decoder at 1024 px on a small Radeon card, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]
def _rows(obs): return (obs.get("head") or {}).get("rows") or []
def gates(obs):
    h = obs.get("head") or {}; bad = [r for r in _rows(obs) if r["tree"] == "main" and r.get("err")]
    return [("trees differ", h.get("trees") == {"fix": True, "main": False}, str(h.get("trees"))), ("main runs out of memory somewhere", bool(bad), str([(r["vae"], r["size"], r["gb"], r["db"]) for r in bad])[:300])]
def head_is_worse(base, head):
    k = lambda r: (r["vae"], tuple(r["size"]), r["gb"], r["db"]); M = {k(r): r for r in _rows({"head": head}) if r["tree"] == "main"}; why = []
    for r in _rows({"head": head}):
        m = M.get(k(r)) or {}
        if r["tree"] == "fix" and not m.get("err") and (r.get("err") or r.get("sha") != m.get("sha")): why.append(f"{k(r)} {r.get('err') or 'other pixels'}")
    return bool(why), "; ".join(why)[:1500] or "every decode main finishes has the same pixels"
def table(obs):
    o = ["| VAE | size | GB | MIOpen | tree | seconds | peak MiB | PSNR to whole | by / error |", "|" + "---|" * 9]
    for r in _rows(obs): o.append(f"| {r['vae']} | {r['size'][0]}x{r['size'][1]} | {r['gb'] or '-'} | {r['db']} | {r['tree']} | {r.get('t')} | {r.get('peak')} | {r.get('psnr', '')} | {(r.get('err') or r.get('by') or '')[:110].replace('|', '/')} |")
    return "\n".join(o)
