#!/usr/bin/env python3
"""Criteria for probes/rdnahosted_probe.py on the WINDOWS gfx1151 runners: an explicit int8 load with no compiled RDNA
tier (UNSLOTH_DIFFUSION_ROCM_COMPILE=0, speed_mode eager) runs W8A8 on the eager RDNA Triton kernels.

Differential. Defect at the base: with compile switched off the RDNA Triton kernels pass their probe on this card,
yet the base has no tier that uses them: FLUX.3 klein and Qwen-Image-2.1 explicit int8 run weight-only. Fixed at the
head: its decisions name the eager tier for both families; every head arm read the hosted int8 ConvRot DiT and ran the
eager RDNA GEMM (counted launches) while every base arm ran none; per step the head beats the base by more than 5% and
more than the A/A spread; its first image (load + first render) is not slower than the base's beyond the base's own
spread; its distance to the compiled-tier render (R1) is not worse than the base's by more than LPIPS 0.005; and the
head with the hosted file switched off (HD1) is the base's weight-only build, pixel for pixel."""

from __future__ import annotations

import statistics

TITLE = "gfx1151 Windows: explicit int8 with no compiled tier reads the hosted ConvRot DiT, eager RDNA W8A8 (base vs head)"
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


def _first(rec: dict):
    w = rec.get("warm") or []
    if rec.get("load_s") is None or not w or not w[0].get("wall_s"):
        return None
    return float(rec["load_s"]) + float(w[0]["wall_s"])


def _hosted(rec: dict) -> bool:
    return any("reads the hosted int8 ConvRot checkpoint" in x for x in rec.get("engage_lines") or [])


def _side(head: dict, fam: str, tags, fn):
    arms = _arms(head, fam)
    return [v for v in (fn(arms[t]) for t in tags if t in arms) if v is not None]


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
        if _reason(head, "decisions_nocompile", f, "eager_w8a8") in (None, "absent"):
            return False
    for fam in FAMS:
        arms = _arms(head, fam)
        if not arms:
            return False
        for tag in ("B1", "B2", "HD1"):
            if tag not in arms or _launches(arms[tag]) != 0:
                return False
        if not _pair(head, fam, "HD1", "B1").get("identical_all"):
            return False
        for tag in ("H1", "H2"):
            if tag not in arms or not _hosted(arms[tag]) or _launches(arms[tag], "rdna_eager_mm_calls") <= 0:
                return False
        t = _timing(head, fam)
        if not t or -t["rel"] < MIN_GAIN or (t["base"] - t["head"]) <= t["spread"]:
            return False
        bf, hf = _side(head, fam, ("B1", "B2"), _first), _side(head, fam, ("H1", "H2"), _first)
        if len(bf) < 2 or len(hf) < 2 or _med(hf) > _med(bf) + (max(bf) - min(bf)):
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
    rows += ["", "| family | arm | tree | env / load | hosted DiT | act_int8 / rdna layers | RDNA GEMM launches (eager "
             "calls) | s/step median | steady s/image median | renders | load s | first image s | LPIPS vs R1 | "
             "max-abs vs R1 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam in FAMS:
        for tag, rec in _arms(head, fam).items():
            lay = rec.get("w8a8_layers") or {}
            p = _pair(head, fam, tag, "R1") if tag != "R1" else {}
            ps, pi = _per_step(rec), _per_image(rec)
            env = ",".join(f"{k.replace('UNSLOTH_', '')}={v}" for k, v in (rec.get("env_extra") or {}).items())
            if (rec.get("load_args") or {}).get("speed_mode"):
                env += f" speed={rec['load_args']['speed_mode']}"
            fi = _first(rec)
            rows.append(f"| {fam} | {tag} | {rec.get('tree')} | {env.replace('RDNA_DIAG=1', '').strip(',') or 'defaults'} | "
                        f"{'yes' if _hosted(rec) else 'no'} | "
                        f"{lay.get('act_int8')}/{lay.get('rdna')} of {lay.get('int8_linears')} | "
                        f"{_launches(rec)} ({_launches(rec, 'rdna_eager_mm_calls')}) | "
                        f"{round(_med(ps), 4) if ps else rec.get('verdict')} | {round(_med(pi), 3) if pi else '-'} | "
                        f"{len(ps)} | {rec.get('load_s')} | {round(fi, 2) if fi else '-'} | "
                        f"{p.get('lpips_mean', '-') if p else '-'} | "
                        f"{p.get('maxabs', '-') if p else '-'} |")
    rows += ["", "| family | base s/step | head s/step | change | A/A spread | base / head load s | base / head first "
             "image s | base / head steady s/image | break-even images | H1-R1 LPIPS | B1-R1 LPIPS | H1-B1 LPIPS | "
             "B2-B1 identical | H2-H1 identical | HD1-B1 identical |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam in FAMS:
        t = _timing(head, fam)
        if not t:
            continue
        bl, hl = _med(_side(head, fam, ("B1", "B2"), lambda r: r.get("load_s"))), _med(
            _side(head, fam, ("H1", "H2"), lambda r: r.get("load_s")))
        bfi, hfi = _med(_side(head, fam, ("B1", "B2"), _first)), _med(_side(head, fam, ("H1", "H2"), _first))
        bs, hs = _med(_side(head, fam, ("B1", "B2"), lambda r: _med(_per_image(r)))), _med(
            _side(head, fam, ("H1", "H2"), lambda r: _med(_per_image(r))))
        gain = (bs - hs) if bs and hs else None
        extra = (hl - bl) if bl is not None and hl is not None else None
        be = "0 (no extra load)" if extra is not None and extra <= 0 else (
            f"{extra / gain:.1f}" if extra is not None and gain and gain > 0 else "-")
        rows.append(f"| {fam} | {t['base']:.4f} | {t['head']:.4f} | {t['rel'] * 100:+.1f}% | {t['spread']:.4f} | "
                    f"{round(bl, 2) if bl is not None else "-"} / {round(hl, 2) if hl is not None else "-"} | {round(bfi, 2) if bfi else '-'} / {round(hfi, 2) if hfi else '-'} | "
                    f"{round(bs, 3) if bs else '-'} / {round(hs, 3) if hs else '-'} | {be} | "
                    f"{_pair(head, fam, 'H1', 'R1').get('lpips_mean')} | {_pair(head, fam, 'B1', 'R1').get('lpips_mean')} | "
                    f"{_pair(head, fam, 'H1', 'B1').get('lpips_mean')} | "
                    f"{_pair(head, fam, 'B2', 'B1').get('identical_all')} | "
                    f"{_pair(head, fam, 'H2', 'H1').get('identical_all')} | "
                    f"{_pair(head, fam, 'HD1', 'B1').get('identical_all')} |")
    return "\n".join(rows)
