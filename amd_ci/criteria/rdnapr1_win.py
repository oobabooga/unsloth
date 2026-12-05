#!/usr/bin/env python3
"""Criteria for probes/rdnapr1_probe.py on the WINDOWS gfx1151 runners.

PR 1, differential. Defect at the base: Studio stubs torchao on Windows ROCm, and a ROCm int8 seed finds no hosted
int8 ConvRot source (decisions ``hosted_source`` None for FLUX.3 klein and Qwen-Image-2.1), so every explicit int8 load
quantises the dense shards at load. Fixed at the head: the decisions find the hosted file for both families; every
head arm (compiled default) logs the hosted read and no base arm does; the head's first image (load + first render)
beats the base's by more than the base's A/A spread; steady s/step stays within max(A/A spread, 3%) of the base;
LPIPS of the head render against main's compiled render <= 0.02.

v2 (eager RDNA W8A8 reading the hosted file, no compiled tier) is reported in the table with its own gate line, not
judged here: the v2 arms read the hosted file and run the eager RDNA GEMM, first image not slower than main beyond
main's A/A spread, faster per step by > 5%."""

from __future__ import annotations

import statistics

TITLE = "gfx1151 Windows: the hosted int8 ConvRot DiT is read although torchao is stubbed (PR 1), plus v2 eager W8A8"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "exclusive_gpu", "nvidia", "multi_gpu"]
FAMS = {"klein": "flux.3-klein", "q21": "qwen-image-2.1"}
HOSTED_LINE = "reads the hosted int8 ConvRot checkpoint"
LPIPS_BOUND = 0.02


def _arms(head: dict, fam: str) -> dict:
    return {k.split("_", 1)[1]: v for k, v in (head.get("arms") or {}).items() if v.get("family") == fam}


def _med(xs):
    return statistics.median(xs) if xs else None


def _per_step(rec: dict) -> list:
    steps = int((rec.get("params") or {}).get("steps") or 1)
    return [r["denoise_s"] / steps for r in rec.get("renders") or [] if r.get("denoise_s")]


def _per_image(rec: dict) -> list:
    return [r["wall_s"] for r in rec.get("renders") or [] if r.get("wall_s")]


def _first(rec: dict):
    w = rec.get("warm") or []
    if rec.get("load_s") is None or not w or not w[0].get("wall_s"):
        return None
    return float(rec["load_s"]) + float(w[0]["wall_s"])


def _hosted(rec: dict) -> bool:
    return any(HOSTED_LINE in x for x in rec.get("engage_lines") or [])


def _eager_calls(rec: dict) -> int:
    return sum(int(r.get("rdna_eager_mm_calls") or 0) for r in (rec.get("renders") or []) + (rec.get("warm") or []))


def _pair(head: dict, fam: str, a: str, b: str) -> dict:
    sc = (head.get("scores") or {}).get(fam) or {}
    for p in (sc.get("pairs") or []) + (sc.get("vs_ref") or []):
        if p.get("a") == f"{fam}_{a}" and p.get("b") == f"{fam}_{b}":
            return p
    return {}


def _side(head, fam, tags, fn):
    arms = _arms(head, fam)
    return [v for v in (fn(arms[t]) for t in tags if t in arms and arms[t].get("verdict") == "ok") if v is not None]


def _cmp(head: dict, fam: str, base_tags, head_tags) -> dict:
    bs, hs = _side(head, fam, base_tags, lambda r: _med(_per_step(r))), _side(head, fam, head_tags,
                                                                              lambda r: _med(_per_step(r)))
    bf, hf = _side(head, fam, base_tags, _first), _side(head, fam, head_tags, _first)
    bl, hl = _side(head, fam, base_tags, lambda r: r.get("load_s")), _side(head, fam, head_tags,
                                                                           lambda r: r.get("load_s"))
    bi, hi = _side(head, fam, base_tags, lambda r: _med(_per_image(r))), _side(head, fam, head_tags,
                                                                               lambda r: _med(_per_image(r)))
    if len(bs) < 2 or len(hs) < 2 or len(bf) < 2 or len(hf) < 2:
        return {}
    return {"base_step": _med(bs), "head_step": _med(hs), "step_spread": max(max(bs) - min(bs), max(hs) - min(hs)),
            "base_first": _med(bf), "head_first": _med(hf), "first_spread": max(bf) - min(bf),
            "base_load": _med(bl), "head_load": _med(hl), "base_img": _med(bi), "head_img": _med(hi)}


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    out = []
    for name, o in (("base", base), ("head", head)):
        d = o.get("decisions") or {}
        out.append((f"{name} decisions ran on the GPU", d.get("verdict") == "ok" and bool(d.get("gpu")),
                    str(d.get("gpu") or d.get("error"))[:120]))
        out.append((f"{name} torchao is the Windows ROCm stub", bool(d.get("torchao_stubbed")),
                    str(d.get("torchao_stubbed"))))
    pr1 = [t for t, r in (head.get("arms") or {}).items() if t.split("_", 1)[1] in ("B1", "H1", "H2", "B2")]
    bad = [t for t in pr1 if head["arms"][t].get("verdict") != "ok" or not _per_step(head["arms"][t])]
    out.append(("every PR 1 arm rendered", len(pr1) == 8 and not bad, f"{len(pr1)} arms, failed {bad}"))
    return out


def base_shows_defect(base: dict) -> bool:
    d = base.get("decisions") or {}
    src = d.get("hosted_source") or {}
    return d.get("platform") == "win32" and bool(d.get("torchao_stubbed")) and all(
        src.get(f) is None for f in FAMS.values()) and set(src) >= set(FAMS.values())


def head_is_fixed(head: dict) -> bool:
    src = (head.get("decisions") or {}).get("hosted_source") or {}
    if not all(src.get(f) and not str(src.get(f)).startswith("error") for f in FAMS.values()):
        return False
    for fam in FAMS:
        arms = _arms(head, fam)
        if not all(t in arms for t in ("B1", "H1", "H2", "B2")):
            return False
        if any(_hosted(arms[t]) for t in ("B1", "B2")) or not all(_hosted(arms[t]) for t in ("H1", "H2")):
            return False
        c = _cmp(head, fam, ("B1", "B2"), ("H1", "H2"))
        if not c or c["base_first"] - c["head_first"] <= c["first_spread"]:
            return False
        if abs(c["head_step"] - c["base_step"]) > max(c["step_spread"], 0.03 * c["base_step"]):
            return False
        lp = _pair(head, fam, "H1", "B1").get("lpips_mean")
        if lp is None or lp > LPIPS_BOUND:
            return False
    return True


def v2_verdict(head: dict, fam: str) -> str:
    arms = _arms(head, fam)
    if not all(t in arms for t in ("C1", "V1", "V2", "C2")):
        return "NOT RUN"
    if not all(_hosted(arms[t]) and _eager_calls(arms[t]) > 0 for t in ("V1", "V2")):
        return "FAIL (v2 arms did not read the hosted file / run the eager RDNA GEMM)"
    c = _cmp(head, fam, ("C1", "C2"), ("V1", "V2"))
    if not c:
        return "FAIL (arms missing)"
    why = []
    if c["head_first"] > c["base_first"] + c["first_spread"]:
        why.append("first image slower than main beyond its spread")
    if (c["base_step"] - c["head_step"]) / c["base_step"] < 0.05 or c["base_step"] - c["head_step"] <= c["step_spread"]:
        why.append("per-step gain < 5% or inside the spread")
    return "PASS" if not why else "FAIL (" + "; ".join(why) + ")"


def _fmt(x, nd = 3):
    return "-" if x is None else f"{x:.{nd}f}"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    rows = ["| state | torchao stubbed | klein hosted source | qwen-2.1 hosted source |", "|---|---|---|---|"]
    for name in ("base", "head"):
        d = (obs.get(name) or {}).get("decisions") or {}
        src = d.get("hosted_source") or {}
        rows.append(f"| {name} | {d.get('torchao_stubbed')} | {src.get('flux.3-klein')} | {src.get('qwen-image-2.1')} |")
    rows += ["", "| family | arm | tree | env | hosted read | eager RDNA GEMM calls | s/step | steady s/image | load s | "
             "first image s | LPIPS vs B1 | max-abs vs B1 |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fam in FAMS:
        for tag, rec in _arms(head, fam).items():
            ps, pi, fi = _per_step(rec), _per_image(rec), _first(rec)
            p = _pair(head, fam, tag, "B1") if tag != "B1" else {}
            env = ",".join(f"{k.replace('UNSLOTH_', '')}={v}" for k, v in (rec.get("env_extra") or {}).items()
                           if k != "RDNA_DIAG") or "defaults"
            rows.append(f"| {fam} | {tag} | {rec.get('tree')} | {env} | {'yes' if _hosted(rec) else 'no'} | "
                        f"{_eager_calls(rec)} | {_fmt(_med(ps), 4) if ps else rec.get('verdict')} | "
                        f"{_fmt(_med(pi)) if pi else '-'} | {rec.get('load_s')} | {_fmt(fi, 2) if fi else '-'} | "
                        f"{p.get('lpips_mean', '-') if p else '-'} | {p.get('maxabs', '-') if p else '-'} |")
    rows += ["", "| comparison | family | base s/step | head s/step | change | A/A s/step | load s base / head | "
             "first image s base / head | first-image A/A | steady s/image base / head | LPIPS head vs base | "
             "base A/A identical | head A/A identical | verdict |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, bt, ht, pa, aa, hh in (("PR 1: main vs PR 1, compiled default", ("B1", "B2"), ("H1", "H2"), "H1:B1",
                                       "B2:B1", "H2:H1"),
                                      ("v2: main vs v2, COMPILE=0", ("C1", "C2"), ("V1", "V2"), "V1:C1", "C2:C1",
                                       "V2:V1")):
        for fam in FAMS:
            c = _cmp(head, fam, bt, ht)
            if not c:
                rows.append(f"| {label} | {fam} | - | - | - | - | - | - | - | - | - | - | - | NOT RUN |")
                continue
            a, b = pa.split(":")
            verdict = v2_verdict(head, fam) if label.startswith("v2") else "judged above"
            rows.append(
                f"| {label} | {fam} | {_fmt(c['base_step'], 4)} | {_fmt(c['head_step'], 4)} | "
                f"{(c['head_step'] - c['base_step']) / c['base_step'] * 100:+.1f}% | {_fmt(c['step_spread'], 4)} | "
                f"{_fmt(c['base_load'], 1)} / {_fmt(c['head_load'], 1)} | {_fmt(c['base_first'], 1)} / "
                f"{_fmt(c['head_first'], 1)} | {_fmt(c['first_spread'], 2)} | {_fmt(c['base_img'])} / "
                f"{_fmt(c['head_img'])} | {_pair(head, fam, a, b).get('lpips_mean')} | "
                f"{_pair(head, fam, *aa.split(':')).get('identical_all')} | "
                f"{_pair(head, fam, *hh.split(':')).get('identical_all')} | {verdict} |")
    return "\n".join(rows)
