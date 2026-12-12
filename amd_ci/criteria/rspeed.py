#!/usr/bin/env python3
"""Criteria for probes/rspeed_probe.py: ROCm 2D VAE layout and FP8 Auto eager on gfx1151. Measurement only
(DIAGNOSTIC): gates prove each arm ran its own tree and variant (VAE layout / speed tier) and rendered; the table
carries H (head default) vs K (head with the kill switch = main's behaviour) and the base arms."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: ROCm 2D VAE contiguous + FP8 Auto eager (head) vs main behaviour (K), interleaved, exclusive GPU"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu"]


def _arms(obs: dict, side: str) -> list:
    return (obs.get(side) or {}).get("arms") or []


def _med(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return round(st.median(v), 4) if v else None


def _expect(a: dict) -> tuple:
    s, v = a.get("scenario", ""), a.get("variant")
    if s.startswith("vae:"):
        want = {"H": "contiguous", "K": "channels_last", "B": "channels_last"}.get(v)
        return ("vae_layout", want)
    want = {"H": "eager", "K": "off", "B": "off", "E": "eager", "HC": "eager"}.get(v)
    return ("speed_mode", want)


def _ok_variant(a: dict) -> bool:
    key, want = _expect(a)
    if key == "vae_layout":
        return a.get("vae_layout") == want
    return str((a.get("status") or {}).get("speed_mode")) == want


def gates(obs: dict) -> list:
    allarms = [("base", a) for a in _arms(obs, "base")] + [("head", a) for a in _arms(obs, "head")]
    timed = [(s, a) for s, a in allarms if a.get("round") == "timed"]
    bad = [(s, a.get("label"), a.get("verdict"), str(a.get("error"))[:200]) for s, a in timed if a.get("verdict") != "ok"]
    wrong_var = [(a.get("label"), _expect(a), a.get("vae_layout"), (a.get("status") or {}).get("speed_mode"))
                 for s, a in timed if a.get("verdict") == "ok" and not _ok_variant(a)]
    return [
        ("every timed arm rendered", bool(timed) and not bad, str(bad)[:800]),
        ("every timed arm ran its variant (VAE layout / speed tier)", not wrong_var, str(wrong_var)[:800]),
    ]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only"


def _summ(arms: list, scen: str, var: str) -> dict:
    sel = [a for a in arms if a.get("scenario") == scen and a.get("variant") == var and a.get("round") == "timed"
           and a.get("verdict") == "ok"]
    rep = [g["s_per_image"] for a in sel for g in a.get("gens") or [] if g["gen"] >= 2]
    per_arm_rep = [_med([g["s_per_image"] for g in a.get("gens") or [] if g["gen"] >= 2]) for a in sel]
    step = [g.get("step_ms_med") for a in sel for g in a.get("gens") or [] if g["gen"] >= 2]
    dec = [x for a in sel for g in a.get("gens") or [] if g["gen"] >= 2 for x in g.get("decode_s") or []]
    micro = [a.get("micro_decode_med_s") for a in sel]
    first = [g["s_per_image"] for a in sel for g in a.get("gens") or [] if g["gen"] == 1]
    shas = {}
    for a in sel:
        for g in a.get("gens") or []:
            shas.setdefault(g["gen"], set()).add(g["pix_sha"])
    return {"n": len(sel), "rep": _med(rep), "rep_arms": per_arm_rep, "step": _med(step), "dec": _med(dec),
            "micro": _med(micro), "micro_arms": micro, "first": _med(first), "shas": shas,
            "micro_sha": {a.get("micro_decode_sha") for a in sel}, "load": _med([a.get("load_s") for a in sel]),
            "layout": {a.get("vae_layout") for a in sel},
            "speed": {(a.get("status") or {}).get("speed_mode") for a in sel},
            "attn": {(a.get("status") or {}).get("attention_backend") for a in sel},
            "quant": {(a.get("status") or {}).get("transformer_quant") for a in sel}}


def _pct(h, k):
    return f"{(k / h - 1) * 100:+.1f}%" if h and k else "-"


def _spread(v):
    v = [x for x in v if isinstance(x, (int, float))]
    return f"{(max(v) - min(v)) / st.median(v) * 100:.1f}%" if len(v) > 1 else "-"


def table(obs: dict) -> str:
    head, base = _arms(obs, "head"), _arms(obs, "base")
    scen = (obs.get("head") or {}).get("scenarios") or []
    L = ["H = head default; K = head + kill switch (main's behaviour); B = base tree (main); E = base explicit eager;",
         "HC = head FP8 eager with channels_last VAE. Speedup = K / H - 1 (positive = head faster).", "",
         "| scenario | var | n | layout | speed | quant | attn | load s | first s | repeat s/img (per-arm) | step ms | "
         "decode s (render) | micro decode s (per-arm) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    S = {}
    for s in scen:
        for side, arms, vars_ in (("head", head, ("H", "K", "HC")), ("base", base, ("B", "E"))):
            for v in vars_:
                d = _summ(arms, s, v)
                if not d["n"]:
                    continue
                S[(s, v)] = d
                L.append(f"| {s} | {v} | {d['n']} | {sorted(map(str, d['layout']))} | {sorted(map(str, d['speed']))} | "
                         f"{sorted(map(str, d['quant']))} | {sorted(map(str, d['attn']))} | {d['load']} | {d['first']} | "
                         f"{d['rep']} {d['rep_arms']} | {d['step']} | {d['dec']} | {d['micro']} {d['micro_arms']} |")
    L += ["", "| scenario | render s/img K vs H | step ms K vs H | decode K vs H | micro decode K vs H | "
          "A/A spread H / K (repeat s) | A/A spread H / K (micro) | pixels H==K | pixels K==B | decode out H==K |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in scen:
        h, k, b = S.get((s, "H")), S.get((s, "K")), S.get((s, "B"))
        if not (h and k):
            continue
        same_hk = all(len(h["shas"].get(g, set()) | k["shas"].get(g, set())) == 1 for g in h["shas"])
        same_kb = b is not None and all(len(k["shas"].get(g, set()) | b["shas"].get(g, set())) == 1 for g in b["shas"])
        L.append(f"| {s} | {_pct(h['rep'], k['rep'])} | {_pct(h['step'], k['step'])} | {_pct(h['dec'], k['dec'])} | "
                 f"{_pct(h['micro'], k['micro'])} | {_spread(h['rep_arms'])} / {_spread(k['rep_arms'])} | "
                 f"{_spread(h['micro_arms'])} / {_spread(k['micro_arms'])} | {same_hk} | {same_kb} | "
                 f"{len(h['micro_sha'] | k['micro_sha']) == 1} |")
    hc, e = S.get(("fp8", "HC")), S.get(("fp8", "E"))
    if hc and e:
        same = all(len(hc["shas"].get(g, set()) | e["shas"].get(g, set())) == 1 for g in e["shas"])
        L += ["", f"fp8: head promoted eager (HC, channels_last VAE) pixels == base explicit eager (E): {same}"]
    psn = []
    for a in head + base:
        for g in a.get("gens") or []:
            if g.get("psnr_vs_first") not in (None, "inf"):
                psn.append(f"{a.get('label')} g{g['gen']} vs {g.get('first_label')}: {g['psnr_vs_first']} dB")
    if psn:
        L += ["", "non-identical renders (PSNR vs the first timed arm of the scenario, same seed):", ""] + \
             [f"- {x}" for x in psn[:60]]
    errs = (obs.get("head") or {}).get("errors", []) + (obs.get("base") or {}).get("errors", [])
    if errs:
        L += ["", f"errors: {errs}"]
    return "\n".join(L)
