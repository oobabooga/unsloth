#!/usr/bin/env python3
"""Criteria for probes/rdnaeager_probe.py on the WINDOWS gfx1151 runners: an explicit int8 load with no compiled RDNA
tier (UNSLOTH_DIFFUSION_ROCM_COMPILE=0, speed_mode eager) runs W8A8 on the eager RDNA Triton kernels.

Differential. Defect at the base: with compile switched off the RDNA Triton kernels pass their probe on this card,
yet the base has no tier that uses them (no compiled tier, no eager one): FLUX.3 klein and Qwen-Image-2.1 explicit
int8 run weight-only. Fixed at the head: its decisions name the eager tier for both families; every head arm ran the
eager RDNA GEMM (counted launches) while every base arm ran none; per step the head beats the base by more than 5%
and more than the A/A spread on each family; and its distance to the compiled W8A8 render (R1) is not worse than the
base's by more than LPIPS 0.005. The tile race arms (T*) are reported, not judged here."""

from __future__ import annotations

import statistics

TITLE = "gfx1151 Windows: explicit int8 runs eager RDNA Triton W8A8 when no compiled tier engages (base vs head)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "exclusive_gpu", "nvidia", "multi_gpu"]
MIN_GAIN = 0.05
LPIPS_SLACK = 0.005
FAMS = {"klein": "flux.3-klein", "q21": "qwen-image-2.1"}


def _arms(head: dict, fam: str) -> dict:
    return {k.split("_", 1)[1]: v for k, v in (head.get("arms") or {}).items() if v.get("family") == fam}


def _per_step(rec: dict) -> list:
    steps = int((rec.get("params") or {}).get("steps") or 1)
    return [r["denoise_s"] / steps for r in rec.get("renders") or [] if r.get("denoise_s")]


def _per_image(rec: dict) -> list:
    return [r["wall_s"] for r in rec.get("renders") or [] if r.get("wall_s")]


def _med(xs):
    return statistics.median(xs) if xs else None


def _launches(rec: dict, key: str = "rdna_mm_launches") -> int:
    return sum(int(r.get(key) or 0) for r in (rec.get("renders") or []) + (rec.get("warm") or []))


def _pair(head: dict, fam: str, a: str, b: str) -> dict:
    sc = (head.get("scores") or {}).get(fam) or {}
    for p in (sc.get("pairs") or []) + (sc.get("vs_ref") or []):
        if p.get("a") == f"{fam}_{a}" and p.get("b") == f"{fam}_{b}":
            return p
    return {}


def _timing(head: dict, fam: str) -> dict:
    arms = _arms(head, fam)
    b = [_med(_per_step(arms[t])) for t in ("B1", "B2") if t in arms and _per_step(arms[t])]
    h = [_med(_per_step(arms[t])) for t in ("H1", "H2") if t in arms and _per_step(arms[t])]
    if len(b) < 2 or len(h) < 2:
        return {}
    spread = max(max(b) - min(b), max(h) - min(h))
    mb, mh = _med(b), _med(h)
    return {"base": mb, "head": mh, "spread": spread, "rel": (mh - mb) / mb}


def _reason(o: dict, which: str, fam: str, key: str):
    return (((o.get(which) or {}).get("reasons_first") or {}).get(fam) or {}).get(key)


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    out = []
    for name, o in (("base", base), ("head", head)):
        for which in ("decisions", "decisions_nocompile"):
            d = o.get(which) or {}
            out.append((f"{name} {which} ran on the GPU", d.get("verdict") == "ok" and bool(d.get("gpu")),
                        str(d.get("gpu") or d.get("error"))[:120]))
    timed = [t for t, r in (head.get("arms") or {}).items() if not t.endswith("_W") and not t.endswith("_S1")]
    bad = [t for t in timed if head["arms"][t].get("verdict") != "ok" or not _per_step(head["arms"][t])]
    out.append(("every timed arm rendered", bool(timed) and not bad, f"{len(timed)} arms, failed {bad}"))
    return out


def base_shows_defect(base: dict) -> bool:
    d = base.get("decisions_nocompile") or {}
    if d.get("platform") != "win32" or not d.get("rdna_triton_prepare") or d.get("compile_setting") != "off":
        return False
    return all(not _reason(base, "decisions_nocompile", f, "explicit_int8")
               and _reason(base, "decisions_nocompile", f, "eager_w8a8") in ("absent", None) for f in FAMS.values())


def head_is_fixed(head: dict) -> bool:
    for f in FAMS.values():
        if not _reason(head, "decisions_nocompile", f, "eager_w8a8") or _reason(
                head, "decisions_nocompile", f, "eager_w8a8") == "absent":
            return False
    for fam in FAMS:
        arms = _arms(head, fam)
        if not arms:
            return False
        for tag in ("B1", "B2"):
            if tag not in arms or _launches(arms[tag]) != 0:
                return False
        for tag in ("H1", "H2"):
            if tag not in arms or _launches(arms[tag], "rdna_eager_mm_calls") <= 0:
                return False
        t = _timing(head, fam)
        if not t or -t["rel"] < MIN_GAIN or (t["base"] - t["head"]) <= t["spread"]:
            return False
        h, b = _pair(head, fam, "H1", "R1").get("lpips_mean"), _pair(head, fam, "B1", "R1").get("lpips_mean")
        if h is None or b is None or h > b + LPIPS_SLACK:
            return False
    return True


def _shas(rec: dict) -> list:
    return [r.get("sha") for r in (rec.get("warm") or []) + (rec.get("renders") or []) if r.get("sha")]


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    rows = ["| state | decisions | platform | compile setting | RDNA Triton probe | compile probe | "
            "klein explicit_int8 | klein eager_w8a8 | q21 explicit_int8 | q21 eager_w8a8 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for which in ("decisions", "decisions_nocompile"):
            d = (obs.get(name) or {}).get(which) or {}
            cp = d.get("compile_probe") or {}

            def yn(f, k):
                v = _reason(obs.get(name) or {}, which, f, k)
                return "absent" if v == "absent" else ("yes" if v else "no")

            rows.append(f"| {name} | {which} | {d.get('platform')} | {d.get('compile_setting')} | "
                        f"{d.get('rdna_triton_prepare')} | {cp.get('ok')} | {yn('flux.3-klein', 'explicit_int8')} | "
                        f"{yn('flux.3-klein', 'eager_w8a8')} | {yn('qwen-image-2.1', 'explicit_int8')} | "
                        f"{yn('qwen-image-2.1', 'eager_w8a8')} |")
    rows += ["", "| family | arm | tree | env / load | act_int8 / rdna layers | RDNA GEMM launches (eager calls) | "
             "s/step median | s/image median | renders | load s | LPIPS vs R1 | max-abs vs R1 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam in FAMS:
        for tag, rec in _arms(head, fam).items():
            lay = rec.get("w8a8_layers") or {}
            p = _pair(head, fam, tag, "R1") if tag != "R1" else {}
            ps, pi = _per_step(rec), _per_image(rec)
            env = ",".join(f"{k.replace('UNSLOTH_', '')}={v}" for k, v in (rec.get("env_extra") or {}).items())
            if (rec.get("load_args") or {}).get("speed_mode"):
                env += f" speed={rec['load_args']['speed_mode']}"
            rows.append(f"| {fam} | {tag} | {rec.get('tree')} | {env or 'defaults'} | "
                        f"{lay.get('act_int8')}/{lay.get('rdna')} of {lay.get('int8_linears')} | "
                        f"{_launches(rec)} ({_launches(rec, 'rdna_eager_mm_calls')}) | "
                        f"{round(_med(ps), 4) if ps else rec.get('verdict')} | {round(_med(pi), 3) if pi else '-'} | "
                        f"{len(ps)} | {rec.get('load_s')} | {p.get('lpips_mean', '-') if p else '-'} | "
                        f"{p.get('maxabs', '-') if p else '-'} |")
    rows += ["", "| family | base s/step | head s/step | change | A/A spread | H1-R1 LPIPS | B1-R1 LPIPS | "
             "H1-B1 LPIPS | B2-B1 identical | H2-H1 identical |", "|---|---|---|---|---|---|---|---|---|---|"]
    for fam in FAMS:
        t = _timing(head, fam)
        if not t:
            continue
        rows.append(f"| {fam} | {t['base']:.4f} | {t['head']:.4f} | {t['rel'] * 100:+.1f}% | {t['spread']:.4f} | "
                    f"{_pair(head, fam, 'H1', 'R1').get('lpips_mean')} | {_pair(head, fam, 'B1', 'R1').get('lpips_mean')} | "
                    f"{_pair(head, fam, 'H1', 'B1').get('lpips_mean')} | "
                    f"{_pair(head, fam, 'B2', 'B1').get('identical_all')} | "
                    f"{_pair(head, fam, 'H2', 'H1').get('identical_all')} |")
    arms = _arms(head, "klein")
    t_rows = ["", "| tile race arm | race env | distinct image hashes (all renders) | first render s | "
              "warm s/image median (renders 2..n) | warm s/step | raced-tile launches | races / stored | "
              "identical to T0a |", "|---|---|---|---|---|---|---|---|---|"]
    for tag in ("T0a", "T1a", "T1b", "T0b"):
        rec = arms.get(tag)
        if not rec:
            continue
        pi, ps = _per_image(rec), _per_step(rec)
        rr = rec.get("race_report") or {}
        t_rows.append(f"| {tag} | {(rec.get('env_extra') or {}).get('UNSLOTH_NATIVE_INT8_RDNA_TILE_RACE')} | "
                      f"{len(set(_shas(rec)))} of {len(_shas(rec))} | {pi[0] if pi else '-'} | "
                      f"{round(_med(pi[1:]), 3) if len(pi) > 1 else '-'} | {round(_med(ps[1:]), 4) if len(ps) > 1 else '-'} | "
                      f"{_launches(rec, 'rdna_raced_tile_launches')} | {rr.get('races')} / {rr.get('stored')} | "
                      f"{_pair(head, 'klein', tag, 'T0a').get('identical_all') if tag != 'T0a' else '-'} |")
    return "\n".join(rows + t_rows)
