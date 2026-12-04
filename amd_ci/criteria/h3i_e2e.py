#!/usr/bin/env python3
"""Criteria for probes/h3i_e2e_probe.py (r33 I-6de20c8e, gfx1151): MiniMax-H3-Image bf16 1024^2, base tree vs head
tree (head: ROCm Linear row pitch + MIOpen immediate on the H3-Image load). Every arm runs inside the head step
(B = base, H = head, P = head with UNSLOTH_DIFFUSION_ROCM_WEIGHT_PITCH=0, H0 = the engagement trial), so only the
head observation is read. Rules, fixed before the run:
  * gates: gfx1151; both trees; every arm loaded and rendered; H arms padded > 0 weights; B and P arms padded 0;
  * REGRESSION when an H render (warm-ups included) differs from the same-index P render (the pitch must be
    byte-identical), or when median H wall > median B wall * (1 + max(0.03, A/A)), A/A = larger spread of the
    B1/B2 and H1/H2 arm medians;
  * reported, not gated: H/B and H/P wall ratios, B vs P bytes (MIOpen immediate's own effect), memory per arm.
"""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151 r33 I-6de20c8e: MiniMax-H3-Image bf16 1024^2, ROCm row pitch + MIOpen immediate on its own load"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]
FAM = "h3i"


def _ok(rec):
    return bool(rec) and rec.get("verdict") == "ok" and rec.get("rc") == 0


def _walls(rec):
    return [r.get("wall_s") for r in (rec or {}).get("renders") or [] if isinstance(r.get("wall_s"), (int, float))]


def _den(rec):
    return [r.get("denoise_s") for r in (rec or {}).get("renders") or []
            if isinstance(r.get("denoise_s"), (int, float))]


def _med(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(st.median(xs), 3) if xs else None


def _padded(rec):
    return ((rec or {}).get("pitch") or {}).get("stats", {}).get("padded")


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    env = h.get("env") or {}
    arms = h.get(FAM) or {}
    out = [("gfx1151", str(env.get("arch") or "").startswith("gfx1151"), str(env.get("arch"))),
           ("both trees present", bool(h.get("trees_exist")) and all((h.get("trees_exist") or {}).values()),
            str(h.get("trees_exist"))),
           ("plan ran to the end", not h.get(f"{FAM}_stopped") and len(arms) == len(h.get("plan") or []),
            str(h.get(f"{FAM}_stopped") or len(arms)))]
    bad = {t: (r.get("error") or "")[:300] for t, r in arms.items() if not _ok(r)}
    out.append(("every arm loaded and rendered", bool(arms) and not bad, str(bad)[:800]))
    eng = {t: _padded(r) for t, r in arms.items()}
    out.append(("pitch engaged on H arms only",
                all((v or 0) > 0 for t, v in eng.items() if t.startswith("H"))
                and all(not v for t, v in eng.items() if t[0] in "BP"), str(eng)))
    return out


def _shas(h, tag):
    timed = (h.get(f"{FAM}_shas") or {}).get(tag) or []
    warm = (h.get(f"{FAM}_warm_shas") or {}).get(tag) or []
    return list(warm) + list(timed)


def judge(h: dict):
    arms = h.get(FAM) or {}
    L = []
    p1 = _shas(h, "P1")
    h_vs_p = {t: _shas(h, t) == p1 for t in arms if t[0] in "HP"}
    b_vs_p = _shas(h, "B1") == p1
    pitch_exact = bool(p1) and all(h_vs_p.values())
    G = {k: {t: r for t, r in arms.items() if t[0] == k and t != "H0"} for k in "BHP"}
    meds = {k: [m for m in (_med(_walls(r)) for r in g.values()) if m] for k, g in G.items()}
    pooled = {k: _med([w for r in g.values() for w in _walls(r)]) for k, g in G.items()}
    dpool = {k: _med([w for r in g.values() for w in _den(r)]) for k, g in G.items()}
    aa = max([max(x) / min(x) - 1 for x in (meds["B"], meds["H"]) if len(x) >= 2] or [0.0])
    b, hh, p = pooled["B"], pooled["H"], pooled["P"]
    slow = bool(b and hh and hh > b * (1 + max(0.03, aa)))
    mem = {t: {"uniq": (r.get("pitch") or {}).get("unique_weight_gib"),
               "alloc": (r.get("pitch") or {}).get("memory_allocated_gib"),
               "peak": max([x.get("alloc_gib") or 0 for x in r.get("renders") or []] or [0])} for t, r in arms.items()}
    if not pitch_exact:
        L.append(f"PITCH NOT BYTE-IDENTICAL: H vs P1 {h_vs_p}; psnr {h.get(f'{FAM}_psnr')}")
    L.append(f"bytes H==P1 {h_vs_p} B1==P1 {b_vs_p} | median wall B {b} H {hh} P {p} H/B "
             f"{round(hh / b, 4) if b and hh else None} H/P {round(hh / p, 4) if p and hh else None} "
             f"| median denoise B {dpool['B']} H {dpool['H']} P {dpool['P']} | A/A {round(aa, 4)} "
             f"-> {'SLOWER' if slow else 'ok'} | mem {mem}")
    return (not pitch_exact) or slow, L


def head_is_worse(base: dict, head: dict) -> tuple:
    worse, L = judge(head)
    return worse, " ; ".join(L)


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')} head tree {h.get('tree_sha')} plan {h.get('plan')}"]
    for t, r in (h.get(FAM) or {}).items():
        rows = r.get("renders") or []
        L.append(f"{t} ({r.get('tree')} {r.get('extra')}) {r.get('verdict')} rc {r.get('rc')} load {r.get('load_s')} s "
                 f"arm {r.get('arm_seconds')} s memory_mode {(r.get('status') or {}).get('memory_mode')} "
                 f"quant {(r.get('status') or {}).get('transformer_quant')} walls {[x.get('wall_s') for x in rows]} "
                 f"denoise {[x.get('denoise_s') for x in rows]} peak {[x.get('alloc_gib') for x in rows]} "
                 f"sha {[str(x.get('sha'))[:12] for x in (r.get('warm') or []) + rows]}")
        L.append(f"   pitch {r.get('pitch')}")
        L.append(f"   engage {[x for x in (r.get('engage_lines') or []) if 'pitch' in x or 'MIOpen' in x or 'levers' in x][:8]}")
        if not _ok(r):
            L.append(f"   error {(r.get('error') or '')[:800]}")
            L.append(f"   tail {(r.get('log_tail') or '')[-1500:]}")
    L.append(f"psnr vs {(h.get('plan') or [['?']])[0][0]}: {h.get(f'{FAM}_psnr')}")
    if h.get(f"{FAM}_stopped"):
        L.append(f"STOPPED {h[f'{FAM}_stopped']}")
    if h.get(f"{FAM}_error"):
        L.append(f"error {h[f'{FAM}_error'][-1500:]}")
    L += judge(h)[1]
    return "```\n" + "\n".join(L) + "\n```"
