#!/usr/bin/env python3
"""Criteria for probes/wln_probe.py: Wan2.2-TI2V-5B fused block on gfx1151. Arms differ inside the head step, so nothing
is judged between states: gates prove the run was on gfx1151, every arm finished, the head tree engaged the fused block
(fused count > 0) and the base tree did not (0), and each arm imported its own tree; KEEP / KILL is read from the table."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: Wan2.2-TI2V-5B fused FP32LayerNorm / modulation / residual block, base tree vs head tree"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows"]


def _ok(r):
    return bool(r) and not r.get("error") and r.get("rc") == 0 and not r.get("missing")


def _fused(arm):
    return sum(int((s.get("counts") or {}).get("fused", 0)) for s in (arm.get("shapes") or {}).values())


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    arch = (h.get("env") or {}).get("arch") or ""
    out = [("gfx1151", arch.startswith("gfx1151"), arch)]
    items = ((h.get("args") or {}).get("items") or "").split(",")
    if "micro" in items:
        m = h.get("micro") or {}
        shapes = m.get("shapes") or {}
        out.append(("micro ran", _ok(m) and bool(shapes) and all("speedup" in s for s in shapes.values()),
                    str({k: (s.get("speedup"), s.get("bit_equal"), s.get("verify"), str(s.get("error"))[-200:])
                         for k, s in shapes.items()})))
    if "steps" in items:
        r = h.get("steps") or {}
        arms = r.get("arms") or []
        good = [x for x in arms if _ok(x) and all("med_ms" in s for s in (x.get("shapes") or {}).values())
                and x.get("shapes")]
        heads = [x for x in good if x.get("tree") == "head"]
        bases = [x for x in good if x.get("tree") == "base"]
        out.append(("steps arms ok", len(good) == len(arms) and len(arms) >= 8, f"{len(good)}/{len(arms)}"))
        out.append(("head engaged / base not", bool(heads) and bool(bases) and all(_fused(x) > 0 for x in heads)
                    and all(_fused(x) == 0 for x in bases),
                    str([(x.get("tree"), x.get("install"), _fused(x)) for x in good[:4]])))
        out.append(("each arm imports its own tree", bool(good) and all(
            f"{x['tree']}/studio" in str(x.get("studio_file", "")).replace(chr(92), "/") for x in good),
            str([(x.get("tree"), x.get("studio_file")) for x in good[:2]])))
        out.append(("fp32 reference ran", _ok(r.get("fp32")), str((r.get("fp32") or {}).get("error"))[-300:]))
    if "render" in items:
        r = h.get("render") or {}
        arms = [x for x in (r.get("arms") or []) if x.get("round") != "default"]
        good = [x for x in arms if _ok(x) and len(x.get("renders") or []) == 2]
        out.append(("render arms ok", len(good) == len(arms) and len(arms) >= 6, f"{len(good)}/{len(arms)} "
                    + str([str(x.get("error"))[-300:] for x in arms if x not in good])[:900]))
        heads = [x for x in good if x["tree"] == "head"]
        bases = [x for x in good if x["tree"] == "base"]
        cnt = lambda x, k: sum(int((y.get("counts") or {}).get(k, 0)) for y in x["renders"])
        out.append(("render: head fused > 0 and stock 0, base fused 0",
                    bool(heads) and bool(bases) and all(cnt(x, "fused") > 0 and cnt(x, "stock") == 0 for x in heads)
                    and all(cnt(x, "fused") == 0 for x in bases),
                    str([(x["tree"], x["round"], [y.get("counts") for y in x["renders"]]) for x in good])[:1200]
                    + " guards " + str([(x["tree"], x.get("guard_tally")) for x in heads[:1]])[:1200]))
        par = r.get("parity_vs_base_r0") or {}
        hp = {k: v for k, v in par.items() if "head_r" in k}
        out.append(("render frames bit-identical head vs base", bool(hp) and all(v.get("equal") for v in hp.values()),
                    str(par)[:900]))
        out.append(("render each arm imports its own tree", bool(good) and all(
            f"{x['tree']}/studio" in str(x.get("studio_file", "")).replace(chr(92), "/") for x in good), ""))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (arms differ inside the head step)"


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    L = [f"env {h.get('env')}", f"item seconds {h.get('item_s')}", ""]
    m = h.get("micro")
    if m:
        L.append(f"## micro (one real-dims block, random weights, head tree) install={m.get('install')} "
                 f"attn_fused={m.get('attn_fused')} err={str(m.get('error'))[-500:]}")
        for k, s in (m.get("shapes") or {}).items():
            L.append(f"{k}: " + str({kk: v for kk, v in s.items() if not kk.endswith('_all')})[:1500])
    r = h.get("steps")
    if r:
        L.append("## steps (transformer forward = one denoise step, base tree vs head tree, fresh process per arm)")
        L.append(f"prep {str(r.get('prep'))[:400]}")
        f32 = r.get("fp32") or {}
        L.append(f"fp32 ref: err={str(f32.get('error'))[-300:]} shapes={ {k: s.get('first_ms') for k, s in (f32.get('shapes') or {}).items()} }")
        shapes = sorted({s for x in r.get("arms") or [] for s in (x.get("shapes") or {})})
        for shape in shapes:
            by: dict = {}
            for x in r.get("arms") or []:
                s = (x.get("shapes") or {}).get(shape) or {}
                if s.get("med_ms"):
                    by.setdefault(x["tree"], []).append(s["med_ms"])
                if s.get("error") or x.get("error"):
                    L.append(f"{shape} {x.get('tree')} r{x.get('round')} ERROR {str(s.get('error') or x.get('error'))[-800:]}")
            tok = next(((x.get("shapes") or {}).get(shape, {}).get("tokens") for x in r.get("arms") or []), None)
            L.append(f"### {shape} tokens={tok}")
            for k, v in by.items():
                L.append(f"{k}: med {st.median(v):.1f} ms per-round {v} spread {max(v) / min(v) - 1:.2%}")
            if by.get("base") and by.get("head"):
                L.append(f"speedup {st.median(by['base']) / st.median(by['head']):.4f}x "
                         f"(head faster by {1 - st.median(by['head']) / st.median(by['base']):.2%})")
            L.append("counts/peak " + str([(x.get("tree"), (x.get("shapes") or {}).get(shape, {}).get("counts"),
                                             (x.get("shapes") or {}).get(shape, {}).get("peak_gib")) for x in (r.get("arms") or [])[:2]]))
            L.append(f"parity {(r.get('parity') or {}).get(shape)}")
        L.append(f"install/verified {[(x.get('tree'), x.get('install'), x.get('verified')) for x in (r.get('arms') or [])[:2]]}")
    r = h.get("render")
    if r:
        L.append("## render (Studio VideoBackend begin_load + generate, eager tier, 2nd render timed, fresh process per arm)")
        L.append(f"prep {str(r.get('prep'))[:300]}")
        by: dict = {}
        for x in r.get("arms") or []:
            rs = x.get("renders") or []
            L.append(f"{x.get('tree')} {x.get('round')}: load {x.get('load_s')} s, renders "
                     f"{[(y.get('wall_s'), y.get('counts'), y.get('frames_shape')) for y in rs]} status {x.get('status')} "
                     f"installed {x.get('installed')} verified {x.get('verified')} err {str(x.get('error'))[-600:]}")
            if x.get("round") != "default" and len(rs) == 2:
                by.setdefault(x["tree"], []).append(rs[1]["wall_s"])
        for k, v in by.items():
            L.append(f"{k}: med {st.median(v):.3f} s per-round {v} spread {max(v) / min(v) - 1:.2%}")
        if by.get("base") and by.get("head"):
            L.append(f"render speedup {st.median(by['base']) / st.median(by['head']):.4f}x")
        L.append("guard tallies " + str([(x.get("tree"), x.get("round"), x.get("guard_tally")) for x in r.get("arms") or []])[:3000])
        L.append(f"parity {r.get('parity_vs_base_r0')}")
    return "\n".join(L)
