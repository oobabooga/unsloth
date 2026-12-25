#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Parity gate: run before any timing. Two stacks' parity records (run_cell.py --parity) must describe the same
computation, or the pair is VOID with reasons before a second of timing is spent.

Checks (each a named row in the result; a missing piece of evidence is VOID unless the pair waives that check by
name, and waivers are printed in every report):
  settings     resolved steps / cfg / sampler / scheduler / shift / width / height / frames equal (numbers 1e-6);
               a card sampler_differs trap (accepted_difference, purposes ["timing"]) lists a sampler / scheduler
               difference on a TIMING pair instead of voiding it (and a same-length sigma difference with an
               accepted scheduler); a quality pair stays strict. A sampler / scheduler Studio does not state
               (HTTP cells see no scheduler class) is covered when the dumped sigmas AND the evaluation rows are
               equal on both stacks (named in the row); a stated, different name still voids
  sigmas      the dumped sigma schedules have the same length and agree to 1e-6 (the H3 19-vs-20 pass bug)
  passes       denoiser evaluations equal (batch items: CFG batched or not costs the same work), and each stack's
               model calls equal the model card's ``expected_passes`` when the card states it
  size         output width / height / frames as rendered equal on both and equal to the resolved settings
  precision    each component's (transformer, text_encoder, vae, audio_vae) precision from the model card's
               formats.<fmt>.studio / .bline ``precision`` blocks (else the backend's report): ``weights`` always
               compared, ``compute`` only when both sides state it; a difference the card lists as an accepted
               difference (models.accepted_differences) is reported under ``accepted_differences``, never voids;
               then each backend's own report of the weights it RAN is checked against its card side
               (precision_observed): a transformer whose reported weights family differs (an int8 card side that
               ran bf16) is VOID even on a bare token, a quantized transformer with no report is VOID as missing,
               other components' bare tokens inform. A text encoder whose precision differs (between the two
               stacks, or between a stack's report and its card side) is VOID like the transformer unless the
               cell declares it (allow_te_precision_mismatch: true + te_precision_mismatch_reason) or the card
               accepts it. The reference UI computes dense text encoders in fp32 (REFERENCE_TE_COMPUTE): a side
               that leaves that compute unstated takes it, and a Studio bf16 / fp16 encode against it is listed as
               the known difference reference_te_fp32_compute, never silent and never VOID by itself.
               --waive precision:<component> waives one component
  noise        quality pairs only: shared noise (run_cell options.shared_noise, noise_layouts.py) when either record
               carries it: both stacks got the SAME canonical tensor (equal canonical_sha, each round trip exact,
               each delivered tensor == canonical rounded to that stack's dtype) and the baseline UI side's own draw
               was that tensor (verified_own) or was replaced by it; otherwise both stacks draw the initial noise on
               the CPU in fp32, and the hashes agree when both stacks report one in the same layout
  png          timing pairs: the PNG zlib level each stack wrote (record parity.png, engines.png_facts, read from
               the returned bytes) is equal, or both records show the level pinned equal (png.pin); a level-0 stored
               PNG decodes ~20x faster on the client than a level-1 one. A record without PNG facts is listed, never
               voided; quality pairs skip it
  cache        BlineUI only: the parity request (and every timed request in timed records) executed nodes > 0 and
               the sampler was not served from cache; a request with no execution facts is flagged
  traps        the model card's traps with a machine-checkable ``check`` name map onto the checks above through
               models.GATE_CHECK; checks enforced outside the pair gate are named (ENFORCED_ELSEWHERE); any other
               name is listed as unchecked, never passed

  python diffusion_bench/parity.py STUDIO_CELL_DIR BLINE_CELL_DIR [--quality] [--family F] [--waive sigmas,...]
  exit 0 = ok, 1 = VOID (parity.json written next to the first record), 2 = usage / unreadable
  python diffusion_bench/parity.py --plan PLAN.json --results DIR     # every pair plan.py scheduled
  exit 0 = all ok, 1 = a group VOID, 3 = records still missing (matrix.py --plan / vm_driver.py call gate_plan
  after the parity slot and turn the VOID groups' timed cells into NOT_RUN)
"""

from __future__ import annotations

import argparse
import ast
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common as C  # noqa: E402
import schema  # noqa: E402

SETTING_KEYS = ("steps", "cfg", "sampler", "scheduler", "shift", "width", "height", "frames")
SIGMA_TOL = 1e-6  # relative to the sigma's own size once it exceeds 1 (sigma_delta)


def sigma_delta(x: float, y: float) -> float:
    """|x - y| scaled to sigmas above 1: SDXL starts at sigma 14.6, where the two stacks' float32 schedules differ by
    6.7e-6 (4.6e-7 relative), the same rounding a flow-matching sigma in [0, 1] shows below 1e-6 absolute."""
    return abs(x - y) / max(1.0, abs(x), abs(y))
# Sampler / scheduler names differ across stacks for the same algorithm; compare these canonical names.
ALIASES = {"euler": "euler", "flowmatcheulerdiscretescheduler": "euler", "flow_match_euler": "euler",
           "euler_discrete": "euler", "eulerdiscretescheduler": "euler", "simple": "simple", "normal": "normal",
           "beta": "beta", "sgm_uniform": "sgm_uniform", "karras": "karras", "euler_a": "euler_ancestral",
           "eulerancestraldiscretescheduler": "euler_ancestral", "dpmsolvermultistepscheduler": "dpmpp_2m",
           "unipcmultistepscheduler": "uni_pc", "unipc": "uni_pc"}
PRECISION_ALIASES = {"bfloat16": "bf16", "torch.bfloat16": "bf16", "float16": "fp16", "half": "fp16",
                     "float32": "fp32", "float": "fp32", "int8_convrot": "int8", "convrot": "int8",
                     "fp8_e4m3fn": "fp8", "fp8_e4m3fn_fast": "fp8", "float8_e4m3fn": "fp8", "nvfp4": "nvfp4",
                     "default": None, "none": None, "": None}
TRAP_CHECKS = {"pass_count": "passes", "passes": "passes", "sigma_match": "sigmas", "sigmas": "sigmas",
               "cpu_noise": "noise", "gpu_vs_cpu_noise": "noise", "noise": "noise", "size_match": "size",
               "canvas": "size", "precision": "precision", "settings": "settings", "cache_defeat": "cache"}


def sigma_stages(p: dict) -> Optional[list]:
    """[[float, ...] per stage] from parity evidence (``sigma_schedules``, else the single ``sigmas``); None when
    absent or when any entry is not a finite number (a sanitized NaN became null: missing, never a crash)."""
    stages = p.get("sigma_schedules") or ([p["sigmas"]] if p.get("sigmas") else None)
    if not stages:
        return None
    out = []
    for st in stages:
        if not isinstance(st, list) or not st:
            return None
        vals = []
        for x in st:
            if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                return None
            vals.append(float(x))
        out.append(vals)
    return out


def norm_name(v: Any) -> Any:
    if isinstance(v, str):
        k = v.strip().lower()
        return ALIASES.get(k, k)
    return v


def norm_precision(v: Any) -> Optional[str]:
    if v is None:
        return None
    k = str(v).strip().lower().replace("torch.", "")
    return PRECISION_ALIASES.get(k, k)


def same_value(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol = 0, abs_tol = 1e-6)
    return norm_name(a) == norm_name(b)


# ---------------------------------------------------------------------------------------------- expected passes
_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Compare, ast.BoolOp, ast.Name, ast.Load,
            ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Gt, ast.GtE, ast.Lt,
            ast.LtE, ast.Eq, ast.NotEq, ast.And, ast.Or, ast.Not, ast.USub, ast.Call)


def expected_passes(expr: Any, env: dict) -> Optional[int]:
    """Evaluate a card's ``expected_passes`` (an int, or an arithmetic expression over steps / cfg / cfg_batched /
    frames / width / height) without eval's reach. None when it cannot be evaluated."""
    if isinstance(expr, (int, float)):
        return int(expr)
    if not isinstance(expr, str) or not expr.strip():
        return None
    try:
        tree = ast.parse(expr, mode = "eval")
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            return None
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in ("int", "min", "max")):
            return None
    names = {"int": int, "min": min, "max": max, **env}
    try:
        return int(eval(compile(tree, "<expected_passes>", "eval"), {"__builtins__": {}}, names))  # noqa: S307
    except Exception:  # noqa: BLE001
        return None


def load_card(family: Optional[str]) -> Optional[dict]:
    """Agent A's model card through models.load_card, None when the package or the card is absent."""
    if not family:
        return None
    try:
        from models import load_card as _load  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    try:
        return _load(family)
    except Exception:  # noqa: BLE001
        return None


def family_of(rec: dict) -> Optional[str]:
    cell = rec.get("cell") or {}
    # the model card's family first: options.family is the baseline UI's graph key (flux3-klein for flux.3-klein)
    return cell.get("card") or cell.get("family") or (cell.get("options") or {}).get("family")


def group_of(rec: dict) -> dict:
    """{family, variant, target}: what a parity result and a timed pair are matched on (report.py)."""
    cell = rec.get("cell") or {}
    o = cell.get("options") or {}
    return {"family": family_of(rec) or cell.get("model") or rec.get("tag") or "?",
            "variant": str(cell.get("variant") or o.get("format") or o.get("variant") or "default"),
            "target": (rec.get("target") or {}).get("name") or "unknown"}


# ---------------------------------------------------------------------------------------------- checks
def _row(ok: Optional[bool], detail: str, waived: bool = False) -> dict:
    status = "waived" if waived and ok is not True else ("ok" if ok else ("missing" if ok is None else "mismatch"))
    return {"status": status, "detail": detail}


def check_pair(a: dict, b: dict, card: Optional[dict] = None, quality: bool = False, waive: tuple = ()) -> dict:
    """{verdict: ok | VOID, reasons: [...], checks: {name: {status, detail}}, waived: [...]} for two parity records
    (either order; labels come from each record's arm.stack)."""
    la, lb = (a.get("arm") or {}).get("stack") or a.get("tag"), (b.get("arm") or {}).get("stack") or b.get("tag")
    pa, pb = a.get("parity") or {}, b.get("parity") or {}
    checks: dict = {}
    for rec, lab in ((a, la), (b, lb)):
        if rec.get("verdict") != "ok":
            checks[f"record_{lab}"] = _row(False, f"{lab} parity record verdict {rec.get('verdict')}: "
                                                  f"{rec.get('reason')}")
    # settings
    ra, rb = pa.get("resolved") or {}, pb.get("resolved") or {}
    from_cell = [lab for r, lab in ((ra, la), (rb, lb)) if str(r.get("source") or "").startswith("cell")]
    if not ra or not rb:
        checks["settings"] = _row(None, f"resolved settings missing ({la}: {bool(ra)}, {lb}: {bool(rb)})",
                                  "settings" in waive)
    elif from_cell:
        # the backend did not read its settings back (sd.cpp / diffusers fall back to the cell): comparing them
        # would compare the cell with itself
        checks["settings"] = _row(None, f"resolved settings not read back from the stack for {from_cell} "
                                        "(source: cell)", "settings" in waive)
    acc_settings = accepted_settings(card, quality)
    accepted: list = []
    # the shift and the scheduler only build the sigma grid: a stack that resolves the shift dynamically (Studio's
    # FLUX.3 klein pipeline) or takes explicit sigmas (BlineUI's ManualSigmas, Qwen-Image-2.1-Turbo) has no value to
    # report, and then the dumped schedules, when both agree, are the evidence
    ss_a, ss_b = sigma_stages(pa), sigma_stages(pb)
    tol_trap = sigma_tol_trap(card)
    tol = max(SIGMA_TOL, float(tol_trap["sigma_tol"])) if tol_trap else SIGMA_TOL
    sigmas_equal = bool(ss_a and ss_b and len(ss_a) == len(ss_b) and all(len(x) == len(y) for x, y in zip(ss_a, ss_b))
                        and max(sigma_delta(x, y) for st_a, st_b in zip(ss_a, ss_b) for x, y in zip(st_a, st_b)) <= tol)
    # an unstated Studio sampler / scheduler (HTTP cells see no scheduler class; some pipelines keep a family's own
    # sampler) is covered by the work it did: equal dumped sigmas AND equal denoiser evaluation rows on both sides.
    # A stated, different name still voids (unless the card accepts it for timing)
    ia0, ib0 = pa.get("denoiser_items"), pb.get("denoiser_items")
    passes_equal = ia0 is not None and ib0 is not None and ia0 == ib0
    covered: list = []
    if ra and rb and not from_cell:
        mapped = cfg_mapped(a, b, ra, rb, card)
        diff, took = [], []
        image = (card or {}).get("kind", "image") != "video"
        for k in SETTING_KEYS:
            if (ra.get(k) is None and rb.get(k) is None) or same_value(ra.get(k), rb.get(k)) or \
                    (k == "cfg" and mapped):
                continue
            if k == "frames" and image and {ra.get(k), rb.get(k)} <= {None, 1}:
                continue  # an image is one frame: an engine that states frames=1 and a stack that states none agree
            one_unstated = (ra.get(k) is None) != (rb.get(k) is None)
            if k in ("sampler", "scheduler") and one_unstated and sigmas_equal and passes_equal:
                silent = la if ra.get(k) is None else lb
                rec_silent = a if ra.get(k) is None else b
                # Studio over HTTP and the serving engines (SGLang, vLLM-Omni: a scheduler class, no sampler name)
                if (rec_silent.get("arm") or {}).get("stack", silent) in ("studio", "sglang", "vllm_omni"):
                    other = rb.get(k) if ra.get(k) is None else ra.get(k)
                    covered.append(f"{k} unstated by {silent} (other {other!r}): covered by equal sigmas and "
                                   f"{ia0} evaluation rows on both")
                    continue
            if k in ("shift", "scheduler") and one_unstated and sigmas_equal:
                continue
            line = f"{k}: {la}={ra.get(k)!r} {lb}={rb.get(k)!r}"
            if k in acc_settings and ra.get(k) is not None and rb.get(k) is not None:
                took.append(k)
                accepted += [{"id": t.get("id"), "component": k, "detail": line, "note": t.get("note")}
                             for t in acc_settings[k]]
            else:
                diff.append(line)
        checks["settings"] = _row(not diff, "; ".join(diff) or ("equal" + (f" ({mapped})" if mapped else "")
                                                                + (f" (accepted for timing: {took})" if took else "")
                                                                + (f" ({'; '.join(covered)})" if covered else "")),
                                  "settings" in waive)
    else:
        took = []
    # sigmas: every stage (two-stage graphs dump one schedule per stage), each compared; a non-number is missing
    sa, sb = sigma_stages(pa), sigma_stages(pb)
    if not sa or not sb:
        checks["sigmas"] = _row(None, f"sigma dump missing or non-numeric ({la}: {bool(sa)}, {lb}: {bool(sb)})",
                                "sigmas" in waive)
    elif len(sa) != len(sb) or any(len(x) != len(y) for x, y in zip(sa, sb)):
        checks["sigmas"] = _row(False, f"schedule stages / lengths {la}={[len(x) for x in sa]} "
                                       f"{lb}={[len(x) for x in sb]}", "sigmas" in waive)
    else:
        worst = max(sigma_delta(x, y) for st_a, st_b in zip(sa, sb) for x, y in zip(st_a, st_b))
        detail = (f"max |delta| (relative above 1) {worst:.2e} over {sum(len(x) for x in sa)}"
                  + (f" in {len(sa)} stages" if len(sa) > 1 else "") + f" (tol {SIGMA_TOL})")
        if worst > SIGMA_TOL and "scheduler" in took:
            # an accepted schedule difference changes the grid, never its length (the work): timing pairs only
            accepted += [{"id": t.get("id"), "component": "sigmas", "detail": detail, "note": t.get("note")}
                         for t in acc_settings["scheduler"]]
            checks["sigmas"] = _row(True, detail + " (accepted: the card's scheduler difference, same length)")
        elif SIGMA_TOL < worst <= tol:
            # the card's measured rounding of a published sigma list (LTX-2.5 template stage 2: 0.4219 for
            # 0.421875): same grid length and work, reported, never silently passed
            accepted.append({"id": tol_trap.get("id"), "component": "sigmas", "detail": detail,
                             "note": tol_trap.get("note")})
            checks["sigmas"] = _row(True, detail + f" (accepted: card sigma_tol {tol:g})")
        else:
            checks["sigmas"] = _row(worst <= SIGMA_TOL, detail, "sigmas" in waive)
    # passes
    ia, ib = pa.get("denoiser_items"), pb.get("denoiser_items")
    detail = []
    ok: Optional[bool] = None
    if ia is None or ib is None:
        detail.append(f"denoiser evaluation count missing ({la}: {ia}, {lb}: {ib})")
    else:
        ok = ia == ib
        detail.append(f"denoiser evaluations {la}={ia} {lb}={ib}")
    expr = (card or {}).get("expected_passes")
    if expr is not None:
        # the card counts evaluations per sample ROW (a CFG pair is 2 even batched as one call): compare it with
        # denoiser_items; the env is the card's own defaults + pass_vars (stage2_sigmas ...) under the resolved values
        base = {k: v for k, v in ((card or {}).get("defaults") or {}).items()
                if isinstance(v, (int, float, bool)) and not isinstance(v, str)}
        base.update({k: v for k, v in ((card or {}).get("pass_vars") or {}).items() if isinstance(v, (int, float))})
        for p, r, lab in ((pa, ra, la), (pb, rb, lb)):
            env = {**base, **{k: r[k] for k in ("steps", "width", "height") if r.get(k) is not None},
                   "cfg": float(r.get("cfg") if r.get("cfg") is not None else base.get("cfg", 1.0)),
                   "frames": r.get("frames") or base.get("frames") or 1,
                   "cfg_batched": bool(p.get("cfg_batched", True))}
            want = expected_passes(expr, env)
            got = p.get("denoiser_items")
            if want is None:
                detail.append(f"card expected_passes {expr!r} not evaluable for {lab}")
            elif got is None:
                if ok is not False:
                    ok = None  # unknown rows: missing evidence, not a pass
                detail.append(f"{lab} evaluation rows unknown, card expects {want}")
            elif got != want:
                ok = False
                detail.append(f"{lab} evaluated {got} rows ({p.get('denoiser_calls')} calls), card expects {want} "
                              f"({expr})")
            else:
                detail.append(f"{lab} rows {got} == card")
    checks["passes"] = _row(ok, "; ".join(detail), "passes" in waive)
    # size
    oa, ob = pa.get("output") or {}, pb.get("output") or {}
    if not oa or not ob:
        checks["size"] = _row(None, "rendered output size missing", "size" in waive)
    else:
        diff = [f"{k}: {la}={oa.get(k)} {lb}={ob.get(k)}" for k in ("width", "height", "frames") if oa.get(k) != ob.get(k)]
        for o, r, lab in ((oa, ra, la), (ob, rb, lb)):
            for k in ("width", "height", "frames"):
                if r.get(k) is not None and o.get(k) is not None and int(o[k]) != int(r[k]):
                    diff.append(f"{lab} rendered {k}={o[k]} but resolved {r[k]}")
        checks["size"] = _row(not diff, "; ".join(diff) or f"{oa.get('width')}x{oa.get('height')}"
                              + (f"x{oa.get('frames')}" if oa.get("frames") else ""), "size" in waive)
    # edit references: same bytes, size and effective conditioning size on both stacks (edit_refs.py)
    if (card or {}).get("kind") == "edit" or pa.get("edit_refs") or pb.get("edit_refs"):
        import edit_refs as ER  # noqa: PLC0415

        ok_e, det_e = ER.check_pair(pa.get("edit_refs"), pb.get("edit_refs"), la, lb)
        checks["edit_refs"] = _row(ok_e, det_e, "edit_refs" in waive)
    # png encode level (timing pairs)
    if not quality:
        row = check_png(pa, pb, la, lb, waive)
        if row is not None:
            checks["png"] = row
    # precision
    checks["precision"], acc_prec, observed = check_precision(a, b, card, waive)
    accepted += acc_prec
    if observed:
        checks["precision_observed"] = observed
    dense = dense_compute_row(a, b, la, lb)
    if dense is not None and dense[0] is False:
        acc_dense = accepted_dense_compute(a, b, card)
        if acc_dense:
            accepted.append(acc_dense)
            dense = (True, f"{dense[1]}; accepted difference {acc_dense['id']}: {acc_dense['note']}")
    if dense is not None:
        checks["dense_compute"] = _row(dense[0], dense[1], "dense_compute" in waive)
    # noise
    if quality and (pa.get("shared_noise") or pb.get("shared_noise")):
        checks["noise"] = _row(*shared_noise_row(pa.get("shared_noise"), pb.get("shared_noise"), la, lb),
                               "noise" in waive)
    elif quality:
        na, nb = pa.get("noise") or {}, pb.get("noise") or {}
        if not na or not nb:
            checks["noise"] = _row(None, "initial-noise evidence missing", "noise" in waive)
        else:
            bad = []
            for n, lab in ((na, la), (nb, lb)):
                dev = str(n.get("generator_device") or n.get("device") or "")
                if not dev.startswith("cpu"):
                    bad.append(f"{lab} noise drawn on {dev or '?'}")
                if str(n.get("dtype")).replace("torch.", "") not in ("float32", "fp32"):
                    bad.append(f"{lab} noise dtype {n.get('dtype')}")
            if na.get("sha") and nb.get("sha") and na.get("shape") == nb.get("shape") and na["sha"] != nb["sha"]:
                bad.append(f"noise hashes differ ({na['sha']} vs {nb['sha']})")
            checks["noise"] = _row(not bad, "; ".join(bad) or "CPU fp32 on both", "noise" in waive)
    # cache defeat (BlineUI)
    for rec, p, lab in ((a, pa, la), (b, pb, lb)):
        if (rec.get("arm") or {}).get("stack") != "blineui" and not p.get("bline"):
            continue
        bad = cache_problems(rec)
        c = p.get("bline") or {}
        if not c:
            bad.append("no execution facts for the parity request")
        elif not c.get("executed_nodes"):
            bad.append("parity request executed 0 nodes")
        elif c.get("sampler_cached"):
            bad.append("parity request sampler served from cache")
        checks[f"cache_{lab}"] = _row(not bad, "; ".join(bad) or f"{c.get('executed_nodes')} nodes executed",
                                      "cache" in waive)
    # traps: each card trap's check name -> the gate check that enforces it (models.GATE_CHECK), a check that
    # lives outside the gate (ENFORCED_ELSEWHERE), or unchecked (listed, never passed)
    mapped, elsewhere, unchecked = trap_coverage(card)
    if mapped:
        checks["traps_gated"] = {"status": "info", "detail": "; ".join(f"{t} -> {g}" for t, g in mapped)}
    if elsewhere:
        checks["traps_elsewhere"] = {"status": "info", "detail": "; ".join(f"{t} -> {w}" for t, w in elsewhere)}
    if unchecked:
        checks["traps_unchecked"] = {"status": "info", "detail": f"card traps without a gate check: {unchecked}"}
    # a baseline file the card has no official source for must carry its mirror verification (mirror.py)
    import mirror  # noqa: PLC0415

    for rec, lab in ((a, la), (b, lb)):
        mp = mirror.record_problems(rec, card, group_of(rec)["variant"])
        if mp:
            checks[f"mirror_{lab}"] = _row(False, "; ".join(mp))
        elif mirror.staged_of(rec):
            checks[f"mirror_{lab}"] = {"status": "ok", "detail": "; ".join(mirror.staged_lines(rec))}
    ga, gb = group_of(a), group_of(b)
    if (ga["family"], ga["variant"]) != (gb["family"], gb["variant"]):
        # "variant" waives a format difference only (a quality cell against the baseline UI's bf16 truth)
        checks["group"] = _row(False, f"different model / variant: {ga} vs {gb}",
                               ga["family"] == gb["family"] and "variant" in waive)
    reasons = [f"{k}: {v['detail']}" for k, v in checks.items() if v["status"] in ("mismatch", "missing")]
    return {"verdict": "VOID" if reasons else "ok", "reasons": reasons, "checks": checks,
            # a stated compute format no record proves ran (report.py prints it beside the verdict)
            "unverified": list((checks.get("precision") or {}).get("unverified") or []),
            "waived": [k for k, v in checks.items() if v["status"] == "waived"], "pair": [a.get("tag"), b.get("tag")],
            "group": group_of(a), "comparison": (a.get("arm") or {}).get("comparison"), "quality": quality,
            "accepted_differences": accepted, "created": time.time(),
            # the tier the Studio probe RESOLVED: the report holds every timed Studio run of the group to it
            "studio_tier": next((C.resolved_tier(r.get("status_after") or r.get("status")) for r, lab in
                                 ((a, la), (b, lb)) if (r.get("arm") or {}).get("stack") == "studio"), None)}


SHARED_OK = ("injected", "verified_own", "replaced")


def shared_noise_row(na: Optional[dict], nb: Optional[dict], la: str, lb: str) -> tuple:
    """(ok | None, detail) for two records' shared-noise evidence (dbench_hooks.shared_pick of their render): one
    canonical tensor on both (equal canonical_sha, exact round trips, delivered == canonical in each stack's dtype)."""
    bad, miss = [], []
    for n, lab in ((na, la), (nb, lb)):
        if not n:
            miss.append(f"{lab}: no shared-noise evidence")
            continue
        if n.get("action") not in SHARED_OK:
            bad.append(f"{lab}: shared noise not applied ({n.get('action')}"
                       + (f": {n.get('reason')}" if n.get("reason") else "")
                       + (f"; requested {n.get('requested_shape')} vs layout {n.get('stack_shape')}"
                          if n.get("requested_shape") else "") + ")")
            continue
        if not n.get("canonical_sha") or n.get("roundtrip_sha") != n.get("canonical_sha"):
            bad.append(f"{lab}: layout {n.get('layout')} round trip {n.get('roundtrip_sha')} != canonical "
                       f"{n.get('canonical_sha')}")
        if n.get("cast_ok") is False:
            bad.append(f"{lab}: delivered tensor ({n.get('dtype')}) is not the canonical one rounded to that dtype")
    if not bad and not miss:
        if na["canonical_sha"] != nb["canonical_sha"] or na.get("canonical_shape") != nb.get("canonical_shape"):
            bad.append(f"canonical noise differs: {la} {na['canonical_sha']} {na.get('canonical_shape')} vs "
                       f"{lb} {nb['canonical_sha']} {nb.get('canonical_shape')}")
    if bad or miss:
        return (False if bad else None), "; ".join(bad + miss)
    bline = [f"{lab} {n['action']} (own draw {n.get('own_sha')})" for n, lab in ((na, la), (nb, lb))
             if n.get("action") in ("verified_own", "replaced")]
    return True, (f"shared canonical noise {na['canonical_sha']} {na.get('canonical_shape')} on both "
                  f"({la}: {na.get('layout')} {na.get('dtype')}, {lb}: {nb.get('layout')} {nb.get('dtype')})"
                  + (f"; {'; '.join(bline)}" if bline else ""))


def sigma_tol_trap(card: Optional[dict]) -> Optional[dict]:
    """The card trap that accepts a sigma difference up to ``sigma_tol`` (check "sigma_rounding"), else None. Capped
    at 1e-4: a tolerance is for a published list's rounding, never for a different schedule."""
    for t in (card or {}).get("traps") or []:
        if t.get("check") == "sigma_rounding" and t.get("accepted_difference") and \
                isinstance(t.get("sigma_tol"), (int, float)) and 0 < float(t["sigma_tol"]) <= 1e-4:
            return t
    return None


def accepted_settings(card: Optional[dict], quality: bool) -> dict:
    """setting -> [trap] of the card's accepted sampler / scheduler differences (models.accepted_settings): timing
    pairs only, so a quality pair never accepts one."""
    if not card or quality:
        return {}
    try:
        from models import accepted_settings as _acc  # type: ignore

        traps = _acc(card, "timing")
    except Exception:  # noqa: BLE001
        traps = [t for t in card.get("traps") or [] if t.get("accepted_difference")
                 and t.get("check") == "sampler_differs" and "timing" in (t.get("purposes") or [])]
    out: dict = {}
    for t in traps:
        for k in t.get("settings") or []:
            out.setdefault(k, []).append(t)
    return out


# ---------------------------------------------------------------------------------------------- precision
CARD_SIDE = {"studio": "studio", "blineui": "bline"}
# Trap checks a card names that are enforced outside the pair gate (where, for the report).
ENFORCED_ELSEWHERE = {
    "gguf_bline_refused": "plan.py: a baseline-UI GGUF arm of a refused family is NOT_RUN (bline_graphs.GGUF_REFUSED)",
    "h3_qkv_regroup": "builders: H3 DiT files are built through models.convert.h3_qkv_regroup",
    "speed_tier_stated": "record: arm.tier and options.speed_mode are stored per cell",
    "cache_defeated": "gate check cache (nonce + executed nodes > 0 on every timed request)",
    "new_reference_per_render": "run_cell: edit_refs.record_problems voids a timed edit record whose requests reuse "
                                "a reference (references are generated per row seed)",
    "png_compress_equal": "gate check edit_refs (same reference bytes on both stacks) + gate check png (saved outputs)",
}


def gate_check_name(check: Optional[str]) -> Optional[str]:
    """A card trap's check name -> this gate's check name (models.GATE_CHECK, then this module's own aliases)."""
    if not check:
        return None
    try:
        from models import GATE_CHECK  # type: ignore
    except Exception:  # noqa: BLE001
        GATE_CHECK = {}
    return GATE_CHECK.get(check) or TRAP_CHECKS.get(check)


def trap_coverage(card: Optional[dict]) -> tuple:
    """([(trap id, gate check)], [(trap id, where)], [unchecked trap ids]) for the card's machine-checkable traps."""
    mapped, elsewhere, unchecked = [], [], []
    for trap in (card or {}).get("traps") or []:
        name = trap.get("check")
        if not name:
            continue
        tid = trap.get("id") or name
        gate = gate_check_name(name)
        if gate:
            mapped.append((tid, gate))
        elif name in ENFORCED_ELSEWHERE:
            elsewhere.append((tid, ENFORCED_ELSEWHERE[name]))
        else:
            unchecked.append(tid)
    return mapped, elsewhere, unchecked


def norm_weights(v: Any) -> Optional[str]:
    """Storage precision for comparison: lower case, fp8_e4m3fn == fp8, int8 ConvRot == int8_convrot."""
    if v is None:
        return None
    k = str(v).strip().lower().replace("torch.", "")
    k = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "fp8_e4m3fn": "fp8", "float8_e4m3fn": "fp8",
         "convrot": "int8_convrot"}.get(k, k)
    return k or None


def _same_weights(x: str, y: str) -> bool:
    if x == y:
        return True
    # a bare "gguf" names the container only; it matches any gguf:<quant>
    return "gguf" in (x, y) and all(v.startswith("gguf") for v in (x, y))


def _observed(rec: dict) -> dict:
    """The record's own precision report as {component: {weights, compute, strong}}. A dict entry (the backend
    states weights / compute) is strong evidence; a bare string (a file-name token or the pipeline dtype) is weak:
    it is checked against the card but only informs."""
    out = {}
    for comp, v in ((rec.get("parity") or {}).get("precision") or {}).items():
        if isinstance(v, dict):
            out[comp] = {"weights": v.get("weights"), "compute": v.get("compute"), "strong": True}
        elif v is not None:
            out[comp] = {"weights": v, "compute": v, "strong": False}
    return out


def side_precision(rec: dict, card: Optional[dict]) -> tuple:
    """({component: {weights, compute}}, source) for one record: the card's declared precision for the record's
    stack and format when the card has it, else what the backend reported."""
    stack = (rec.get("arm") or {}).get("stack") or schema.stack_of(rec.get("backend"))
    fmt = group_of(rec)["variant"]
    side = CARD_SIDE.get(stack or "")
    fentry = ((card or {}).get("formats") or {}).get(fmt) or {}
    sblock = (fentry.get(side) or {}) if side else {}
    declared = sblock.get("precision")
    if isinstance(declared, dict) and declared:
        out = {c: {"weights": v.get("weights"), "compute": v.get("compute")} for c, v in declared.items()
                if isinstance(v, dict)}
        # ``precision_on.<GPU>``: what this stack runs on that GPU when it differs (Studio keeps its dense text
        # encoder on a T4, and an fp16-only card has no bf16 VAE); read from Studio's own load log, card-cited
        gpu = gpu_key(rec)
        over = ((sblock.get("precision_on") or {}).get(gpu) or {}) if gpu else {}
        for c, v in over.items():
            if isinstance(v, dict):
                out[c] = {"weights": v.get("weights"), "compute": v.get("compute")}
        # a component the card leaves unknown (weights null: never confirmed) takes the backend's STRONG report
        # of what it loaded (Studio's H3 audio VAE: the module's own parameter dtype)
        obs = _observed(rec)
        filled = [c for c, v in out.items() if v["weights"] is None and (obs.get(c) or {}).get("strong")]
        for c in filled:
            out[c] = {"weights": obs[c]["weights"], "compute": obs[c]["compute"]}
        te_src = studio_te_side(rec, stack, out)
        ref = reference_te_compute(stack, out)
        return out, (f"card {fmt}.{side}" + (f" (precision_on {gpu}: {sorted(over)})" if over else "")
                     + (f" + backend report ({', '.join(filled)})" if filled else "") + te_src + ref)
    obs = _observed(rec)
    out = {c: {"weights": v["weights"], "compute": v["compute"] if v["strong"] else None} for c, v in obs.items()}
    return out, "backend report" + reference_te_compute(stack, out)


# Studio's text-encoder request (run_cell options.text_encoder_quant) -> the weights family it loads. Unset / None /
# "auto" = Studio's own choice (te_quant_auto, size-gated: on a B200 after unsloth#20787 a bf16 encoder whenever it
# fits), so the card's Studio side, written from te_quant_auto, is not what ran.
STUDIO_TE_PIN_WEIGHTS = {"none": "bf16", "off": "bf16", "bf16": "bf16", "dense": "bf16", "fp8": "fp8",
                         "fp8_dynamic": "fp8", "int8": "int8", "nvfp4": "nvfp4"}
STUDIO_TE_UNPINNED = (None, "", "auto", "default")


def studio_te_pin_of(rec: dict) -> tuple:
    """(pinned, value) for a Studio record's options.text_encoder_quant: pinned False for an absent key, None or
    "auto" (Studio decides)."""
    o = (rec.get("cell") or {}).get("options") or {}
    v = o.get("text_encoder_quant")
    k = str(v).strip().lower() if v is not None else None
    return (k not in STUDIO_TE_UNPINNED), k


def studio_te_resolved(rec: dict) -> Optional[str]:
    """The text-encoder weights Studio says it loaded (status_after / status: resolved.text_encoder_quant.value, else
    status.text_encoder_quant with None = dense at status.dtype), as a weights token; None when not stated."""
    for key in ("status_after", "status"):
        st = rec.get(key)
        if not isinstance(st, dict) or not st:
            continue
        ent = (st.get("resolved") or {}).get("text_encoder_quant")
        if isinstance(ent, dict) and ent.get("value") is not None:
            v = str(ent["value"]).strip().lower()
            return "bf16" if v in ("off", "none", "false", "dense") else v
        if "text_encoder_quant" in st:
            v = st.get("text_encoder_quant")
            return norm_weights(st.get("dtype") or "bf16") if v in (None, "", "off", "none") else str(v).lower()
    return None


def studio_te_side(rec: dict, stack: Optional[str], prec: dict) -> str:
    """A Studio card side's text encoder replaced, in place, by what this cell asked for or ran: the pin when the
    cell pins options.text_encoder_quant (run_cell.studio_te_pin VOIDs a cell that resolved another family), else
    Studio's own resolved encoder when the record states it (an Auto arm: the card's te_quant_auto claim may be
    stale on this GPU). Returns the source suffix ("" when the card side stands)."""
    if stack != "studio" or not isinstance(prec.get("text_encoder"), dict):
        return ""
    pinned, v = studio_te_pin_of(rec)
    card_w = prec["text_encoder"].get("weights")
    if pinned:
        w = STUDIO_TE_PIN_WEIGHTS.get(v, v)
        src = f" + text_encoder pinned {v!r}"
    else:
        w = studio_te_resolved(rec)
        if w is None:
            return ""
        src = f" + text_encoder resolved {w!r} (Studio's own choice)"
    if weight_family(w) == weight_family(card_w):
        return ""  # same family as the card: the card's finer token (int8_convrot) stands
    prec["text_encoder"] = {"weights": w, "compute": w if weight_family(w) in DENSE else None}
    return src


def studio_auto_te(rec: dict) -> bool:
    """A Studio cell that sets options.text_encoder_quant to None / "auto" explicitly: the Auto arm (make_spec's
    auto = {transformer_quant: None, text_encoder_quant: None}), whose encoder is Studio's own choice by design."""
    o = (rec.get("cell") or {}).get("options") or {}
    return ((rec.get("arm") or {}).get("stack") or schema.stack_of(rec.get("backend"))) == "studio" and \
        "text_encoder_quant" in o and not studio_te_pin_of(rec)[0]


STUDIO_AUTO_TE_REASON = ("Studio Auto arm: the text encoder is Studio's own choice (options.text_encoder_quant "
                         "unset; status.resolved says which); its speed / VRAM are the default's, not an "
                         "equal-precision pair (the s_<fmt>_main_te* arm pins the baseline UI's encoder)")


# The reference UI computes every dense text encoder in fp32 from its stored bf16 / fp16 weights: bline/sd.py
# CLIP.__init__ calls patcher.set_model_compute_dtype(torch.float32) ("Match torch.float32 hardcode upcast in TE
# implemention"), checked at v0.46.0; the FLUX.2 klein parity work measured its GPU encode within 3e-7 of a CPU fp32
# encode. Cards leave that compute unstated ("not traced"), so a Studio bf16 encode against it used to pass silently.
REFERENCE_TE_COMPUTE = "fp32"
REFERENCE_TE_COMPUTE_ID = "reference_te_fp32_compute"
REFERENCE_TE_COMPUTE_NOTE = ("the reference UI computes dense text encoders in fp32 from the stored weights "
                             "(bline/sd.py CLIP set_model_compute_dtype(float32)); this side encodes at its weights "
                             "dtype: a known, labelled difference (prompt conditioning differs at bf16 rounding)")


def reference_te_compute(stack: Optional[str], prec: dict) -> str:
    """Fill the reference UI's effective text-encoder compute (REFERENCE_TE_COMPUTE) into ``prec`` in place when the
    encoder's weights are dense and its compute is unstated; returns the source suffix naming it ("" when nothing
    was filled). Quantized encoders keep what their card / report says."""
    te = prec.get("text_encoder")
    if stack != "blineui" or not isinstance(te, dict) or te.get("compute") is not None:
        return ""
    if weight_family(te.get("weights")) not in DENSE:
        return ""
    prec["text_encoder"] = {**te, "compute": REFERENCE_TE_COMPUTE}
    return f" + text_encoder compute {REFERENCE_TE_COMPUTE} (reference UI upcasts dense text encoders)"


def te_declaration(rec: dict) -> tuple:
    """(declared, reason) for a record whose cell (options) or arm declares a text-encoder precision mismatch on
    purpose: ``allow_te_precision_mismatch: true`` with ``te_precision_mismatch_reason``, or the reason itself as
    the value. A bare true without a reason is (False, "declared without a reason"): it does not count."""
    for src in (((rec.get("cell") or {}).get("options") or {}), (rec.get("arm") or {})):
        v = src.get("allow_te_precision_mismatch")
        if v in (None, False):
            continue
        reason = v if isinstance(v, str) else src.get("te_precision_mismatch_reason")
        if isinstance(v, dict):
            reason = v.get("reason") if v.get("allow", True) else None
        if isinstance(reason, str) and reason.strip():
            return True, reason.strip()
        return False, "allow_te_precision_mismatch declared without a reason (te_precision_mismatch_reason)"
    if studio_auto_te(rec):
        return True, STUDIO_AUTO_TE_REASON
    return False, None


def te_declared_pair(a: dict, b: dict, la: str, lb: str) -> tuple:
    """(reason | None, problem | None) over both records of a pair: the first valid declaration, or why one is not
    valid."""
    problem = None
    for rec, lab in ((a, la), (b, lb)):
        ok, why = te_declaration(rec)
        if ok:
            return f"{lab}: {why}", None
        problem = problem or (f"{lab}: {why}" if why else None)
    return None, problem


def gpu_key(rec: dict) -> Optional[str]:
    """The record's target GPU key (plan.est_key: T4 / L4 / A100-40 / G4), None when unknown."""
    tgt = rec.get("target") if isinstance(rec.get("target"), dict) else {}
    tname = (((rec.get("cell") or {}).get("options") or {}).get("target") or {}).get("name") or tgt.get("name")
    if not tname:
        return None
    try:
        import plan as _plan  # noqa: PLC0415

        return _plan.est_key(tname)
    except Exception:  # noqa: BLE001
        return None


def accepted_for(card: Optional[dict], fmt: str, gpu: Optional[str] = None) -> dict:
    """component -> [trap] of the card's accepted precision differences for this format (models.accepted_differences:
    traps with ``accepted_difference: true`` whose ``formats`` hold ``fmt``)."""
    out: dict = {}
    if not card:
        return out
    try:
        from models import accepted_differences  # type: ignore

        traps = accepted_differences(card, fmt)
    except Exception:  # noqa: BLE001
        traps = [t for t in card.get("traps") or [] if t.get("accepted_difference") and fmt in (t.get("formats") or [])]
    for t in traps:
        if gate_check_name(t.get("check")) not in (None, "precision"):
            continue
        if t.get("gpus") and gpu not in t["gpus"]:
            continue  # a difference the card accepts only on some GPUs (Studio's dense T4 text encoder)
        for comp in t.get("components") or []:
            out.setdefault(comp, []).append(t)
    return out


def check_precision(a: dict, b: dict, card: Optional[dict], waive: tuple = ()) -> tuple:
    """(row, accepted[], observed_row | None). Per component: ``weights`` always compared, ``compute`` only when
    both sides state it; a difference the card lists as an accepted difference for this format is reported in
    ``accepted`` and does not void the pair. ``waive`` may hold "precision" (all) or "precision:<component>"."""
    la, lb = (a.get("arm") or {}).get("stack") or a.get("tag"), (b.get("arm") or {}).get("stack") or b.get("tag")
    qa, src_a = side_precision(a, card)
    qb, src_b = side_precision(b, card)
    fmt = group_of(a)["variant"]
    gpus = {gpu_key(a), gpu_key(b)}
    acc_map = accepted_for(card, fmt, next(iter(gpus)) if len(gpus) == 1 else None)
    comps = sorted(set(qa) | set(qb))
    if not comps:
        return _row(None, "component precision missing on both", "precision" in waive), [], None
    diff, miss, accepted, waived = [], [], [], []
    te_reason, te_problem = te_declared_pair(a, b, la, lb)
    for c in comps:
        x, y = qa.get(c) or {}, qb.get(c) or {}
        wx, wy = norm_weights(x.get("weights")), norm_weights(y.get("weights"))
        cx, cy = norm_weights(x.get("compute")), norm_weights(y.get("compute"))
        problems = []
        if wx is None or wy is None:
            gap = f"{c} weights unknown ({la}={x.get('weights')!r}, {lb}={y.get('weights')!r})"
        else:
            gap = None
            if c == "text_encoder" and not _same_weights(wx, wy) and weight_family(wx) == weight_family(wy):
                # one precision family, two quantizers (Studio's int8 encoder vs the reference's int8_convrot
                # file): equal precision for this gate, named so the scheme difference is never silent
                accepted.append({"id": "te_same_family", "component": c,
                                 "detail": f"{c} weights {la}={x.get('weights')} {lb}={y.get('weights')}",
                                 "note": f"same text-encoder precision family ({weight_family(wx)}), "
                                         "quantizer / file differs"})
            elif not _same_weights(wx, wy):
                problems.append(f"{c} weights {la}={x.get('weights')} {lb}={y.get('weights')}")
        if cx is not None and cy is not None and cx != cy:
            problems.append(f"{c} compute {la}={x.get('compute')} {lb}={y.get('compute')}")
        if f"precision:{c}" in waive and (problems or gap):
            waived.append(c)
            continue
        if c == "text_encoder" and problems and not gap:
            # the reference UI's fp32 encode against a dense bf16 / fp16 one with the same weights: the known,
            # labelled difference (never silent, never VOID by itself)
            ref_cmp = [p for p in problems if " compute " in p]
            if ref_cmp and _reference_compute_gap(x, y, la, lb, a, b):
                lab = la if (a.get("arm") or {}).get("stack") != "blineui" else lb
                accepted.append({"id": REFERENCE_TE_COMPUTE_ID, "component": c, "detail": ref_cmp[0],
                                 "label": f"{lab} text encoder computed at {cx if lab == la else cy}, reference "
                                          f"{REFERENCE_TE_COMPUTE}", "note": REFERENCE_TE_COMPUTE_NOTE})
                problems = [p for p in problems if p not in ref_cmp]
            if problems and c not in acc_map and te_reason:
                accepted.append({"id": "declared_te_precision_mismatch", "component": c,
                                 "detail": "; ".join(problems), "note": f"declared by the cell: {te_reason}"})
                continue
            if problems and c not in acc_map and te_problem:
                problems = [f"{p} ({te_problem})" for p in problems]
            if not problems:
                continue
        if problems and not gap and c in acc_map:
            accepted += [{"id": t.get("id"), "component": c, "detail": "; ".join(problems), "note": t.get("note")}
                         for t in acc_map[c]]
            continue
        diff += problems  # (missing evidence is never an accepted difference: only a stated, differing value is)
        if gap:
            miss.append(gap)
    status: Optional[bool] = False if diff else (None if miss else True)
    parts = diff + miss + ([f"accepted: {', '.join(sorted({x['id'] for x in accepted}))}"] if accepted else []) + \
        ([f"waived components: {waived}"] if waived else [])
    row = _row(status, "; ".join(parts) or "equal", "precision" in waive)
    row["sources"] = {la: src_a, lb: src_b}
    # the stack's own report (what ran) checked against the card side it was declared by: the observed WEIGHTS
    # against the card's weights, so a quantized arm that silently loaded dense weights is VOID
    te_ok = "text_encoder" in acc_map or te_reason is not None
    observed = observed_problems(a, b, qa, qb, src_a, src_b, la, lb, fmt, te_declared = te_ok)
    if observed is not None and observed["status"] == "mismatch" and "precision" in waive:
        observed = _row(False, observed["detail"], True)
    unv = dispatch_unverified(((a, qa, la), (b, qb, lb)))
    if unv:
        row["unverified"] = unv
    return row, accepted, observed


def _reference_compute_gap(x: dict, y: dict, la: str, lb: str, a: dict, b: dict) -> bool:
    """True when the text-encoder compute difference of a pair is exactly the reference UI's fp32 encode against
    the other stack's dense encode of the same weights (x / y: each side's {weights, compute})."""
    sides = {(a.get("arm") or {}).get("stack"): x, (b.get("arm") or {}).get("stack"): y}
    ref = sides.get("blineui")
    other = [v for k, v in sides.items() if k != "blineui"]
    if ref is None or len(other) != 1 or norm_weights(ref.get("compute")) != REFERENCE_TE_COMPUTE:
        return False
    o = other[0]
    wo, wr = norm_weights(o.get("weights")), norm_weights(ref.get("weights"))
    return (wo is not None and wr is not None and _same_weights(wo, wr) and weight_family(wo) in DENSE
            and norm_weights(o.get("compute")) in DENSE and norm_weights(o.get("compute")) != REFERENCE_TE_COMPUTE)


# compute formats whose kernel a stack picks at run time: quantised weights can still run a dense matmul (the
# baseline UI dequantises when its fast path is unavailable), so a weights token or a requested dtype does not prove
# the timed arm ran that format's kernels
DISPATCH_FAMILIES = ("nvfp4", "mxfp4", "fp8", "int4", "w4a8")


def dispatch_evidence(rec: dict, fam: str) -> Optional[str]:
    """Where the record shows the ``fam`` kernels actually ran (None = nowhere): Studio's own resolved decision
    record (transformer_quant applied as that scheme), or an engagement / server log line naming it."""
    st = rec.get("status_after") or rec.get("status") or {}
    st = st if isinstance(st, dict) else {}
    ent = (st.get("resolved") or {}).get("transformer_quant")
    if isinstance(ent, dict) and str(ent.get("status")) == "applied" and fam in str(ent.get("value")).lower():
        return f"status.resolved.transformer_quant={ent.get('value')!r}"
    eng = rec.get("engagement") or {}
    for name, lev in (eng.get("levers") or {}).items():
        if isinstance(lev, dict) and lev.get("engaged") is True and fam in f"{name} {lev.get('evidence')}".lower():
            return f"engagement lever {name}"
    for ln in eng.get("bline_log_lines") or []:
        if fam in str(ln).lower():
            return f"log: {str(ln)[:120]}"
    return None


def dispatch_unverified(sides) -> list:
    """['<stack> transformer compute <fam>: UNVERIFIED (...)'] for each side whose transformer compute is a
    runtime-dispatched format with no evidence the kernels ran (a file-name token or the requested dtype only)."""
    out = []
    for rec, q, lab in sides:
        comp = (q.get("transformer") or {})
        fam = weight_family(comp.get("compute")) or weight_family(comp.get("weights"))
        if fam in DISPATCH_FAMILIES and dispatch_evidence(rec, fam) is None:
            out.append(f"{lab} transformer compute {fam}: UNVERIFIED (weights / requested dtype only, no dispatch "
                       "evidence: a dense fallback matmul would look the same)")
    return out


DENSE = ("bf16", "fp16", "fp32")


def weight_family(v: Any) -> Optional[str]:
    """A weights token's storage family: bf16 / fp16 / fp32 / fp8 / int8 / nvfp4 / mxfp4 / nf4 / gguf / other."""
    k = norm_weights(v)
    if not k or k in ("default", "none", "?"):
        return None
    if k.startswith("gguf") or re.match(r"^(q\d|iq\d)", k):
        return "gguf"
    for fam in ("fp8", "int8", "nvfp4", "mxfp4", "nf4", "int4", "w6a8", "w4a8"):
        if k.startswith(fam):
            return fam
    if k.startswith(("float8", "fp4_mixed")):
        return "fp8" if k.startswith("float8") else k
    return k


def dense_override(rec: dict) -> Optional[str]:
    """The dense dtype a record ran a "bf16" card format in when the target has no bf16 (plan.py sets
    options.dense_dtype = "fp16" on sm75): both stacks run the bf16 files at fp16 there."""
    return ((rec.get("cell") or {}).get("options") or {}).get("dense_dtype")


DTYPE_TOKENS = {"float16": "fp16", "half": "fp16", "fp16": "fp16", "bfloat16": "bf16", "bf16": "bf16",
                "float32": "fp32", "float": "fp32", "fp32": "fp32"}


def dense_token(v: Any) -> Optional[str]:
    """fp16 / bf16 / fp32 for a dtype string ("torch.float16", "bf16"), else None."""
    if v is None:
        return None
    return DTYPE_TOKENS.get(str(v).strip().lower().replace("torch.", ""))


def observed_dense_compute(rec: dict) -> Optional[str]:
    """The transformer compute dtype the stack itself reported: the baseline UI's diffusion-model load line
    ("model weight dtype X, manual cast: Y": Y when set, else X; status_after / status facts), Studio's pipeline
    dtype (status.dtype), else a dense token in the backend's precision report. None when the record states none."""
    for st in (rec.get("status_after") or {}, rec.get("status") or {}):  # the baseline UI loads lazily: after first
        facts = st.get("facts") or {}
        cast = dense_token(facts.get("manual_cast"))
        if cast or facts.get("model_weight_dtype"):
            return cast or dense_token(facts.get("model_weight_dtype"))
    for st in (rec.get("status_after") or {}, rec.get("status") or {}):
        if dense_token(st.get("dtype")):
            return dense_token(st.get("dtype"))
    obs = _observed(rec).get("transformer") or {}  # the backend's own precision report (dense token)
    return dense_token(obs.get("compute")) or dense_token(obs.get("weights"))


def dense_compute_row(a: dict, b: dict, la: str, lb: str) -> Optional[tuple]:
    """(ok, detail) when a dense format runs on an fp16-only card (options.dense_dtype set by plan.py): the dtype is
    planned, not applied by the backends, so each stack's own report must show the same transformer compute dtype
    (a stack that silently ran fp32 on a T4 is not comparable with one that ran fp16). None when not applicable."""
    planned = dense_override(a) or dense_override(b)
    if not planned and not (str(group_of(a).get("variant")) in ("bf16", "fp16") and fp16_only(a, b)):
        return None
    planned = planned or "unplanned: a device without bf16 (tester / unknown target)"
    xa, xb = observed_dense_compute(a), observed_dense_compute(b)
    if xa is None or xb is None:
        return None, f"transformer compute dtype not reported ({la}={xa}, {lb}={xb}; planned {planned})"
    return xa == xb, f"transformer compute {la}={xa} {lb}={xb} (planned {planned})"


def accepted_dense_compute(a: dict, b: dict, card: Optional[dict]) -> Optional[dict]:
    """A card trap {"check": "dense_compute", "accepted_difference": true, "formats": [...], "compute": {stack:
    dtype}} accepts exactly that per-stack transformer compute on an fp16-only card (e.g. the baseline UI's own fp32
    for a family it refuses to run at fp16, against Studio fp16): returns {id, component, detail, note} or None."""
    if not card or not fp16_only(a, b):
        return None
    fmt = str(group_of(a).get("variant"))
    got = {(r.get("arm") or {}).get("stack"): observed_dense_compute(r) for r in (a, b)}
    for t in card.get("traps") or []:
        if t.get("accepted_difference") and t.get("check") == "dense_compute" and fmt in (t.get("formats") or []) \
                and all(got.get(k) == v for k, v in (t.get("compute") or {}).items()) and len(t.get("compute") or {}) == 2:
            return {"id": t.get("id"), "component": "transformer", "note": t.get("note", ""),
                    "detail": ", ".join(f"{k} {v}" for k, v in sorted(got.items()))}
    return None


def fp16_only(*recs) -> bool:
    """A record ran on an NVIDIA device below compute capability 8.0 (no bf16: T4, V100, a tester's 20xx), from its
    own gpu block: the plan may not have known the card (tester:<label>), so the dense check applies anyway."""
    for rec in recs:
        cc = (rec.get("gpu") or {}).get("cc")
        try:
            if cc and float(str(cc)) < 8.0:
                return True
        except ValueError:
            continue
    return False


def observed_problems(a: dict, b: dict, qa: dict, qb: dict, src_a: str, src_b: str, la: str, lb: str,
                      fmt: str, te_declared: bool = False) -> Optional[dict]:
    """The observed-vs-card row, or None. Per record whose precision came from its card side: every component the
    backend reports is compared by weights family against the card's weights. A transformer or text-encoder
    mismatch is VOID even on a bare token (Studio's transformer_quant / text_encoder_quant / dtype, the baseline
    UI's weight_dtype / file name): a pinned bf16 card side whose encoder resolved int8 is not the computation the
    card names. ``te_declared`` (the cell declares the mismatch with a reason, or the card accepts a text-encoder
    difference for this format) turns a text-encoder mismatch into a named note. A quantized transformer with no
    report at all is VOID as missing; other components' bare tokens only inform."""
    void, miss, notes, fp16_cast, declared = [], [], [], [], []
    for rec, q, src, lab in ((a, qa, src_a, la), (b, qb, src_b, lb)):
        if not src.startswith("card"):
            continue
        obs = _observed(rec)
        dense = dense_override(rec)
        half_only = fp16_only_target(rec)
        for c, decl in q.items():
            want = weight_family((decl or {}).get("weights"))
            if want is None:
                continue
            allowed = {want} | ({"bf16", "fp16"} if want == "bf16" and dense == "fp16" else set())
            if want == "bf16" and half_only and c != "transformer" and "fp16" not in allowed:
                # a quantised format's bf16 companion (Qwen-Image-2.1 int8's VAE on a T4, 2026-11-24) runs at fp16
                # on an fp16-only card, the dense_override rule for that component; named in the row, not voided
                allowed = allowed | {"fp16"}
                o = obs.get(c)
                if o is not None and "fp16" in str(o.get("weights")):
                    fp16_cast.append(f"{lab} {c}: bf16 weights ran at fp16 on an fp16-only card (t4_fp16)")
            o = obs.get(c)
            parts = [] if o is None else [p for p in str(o["weights"]).split("+") if p not in ("?", "None", "")]
            got = [g for g in (weight_family(p) for p in parts) if g is not None]
            if not got:
                if c == "transformer" and want not in DENSE:
                    miss.append(f"{lab} transformer: no backend report of the weights it ran (card {fmt} says "
                                f"{decl.get('weights')}): a silent fallback cannot be ruled out")
                continue
            if all(g in allowed for g in got):
                continue
            msg = f"{lab} {c}: backend reported {o['weights']!r}, card {fmt} says {decl.get('weights')}"
            if c == "text_encoder" and te_declared:
                declared.append(msg)
                continue
            (void if (c in ("transformer", "text_encoder") or o["strong"]) else notes).append(msg)
    if void or miss:
        return _row(False if void else None, "; ".join(void + miss))
    if notes or fp16_cast or declared:
        return {"status": "info", "detail": "; ".join(
            (["weak evidence (file-name token / pipeline dtype) differs from the card: " + "; ".join(notes)]
             if notes else []) + fp16_cast
            + (["declared text-encoder mismatch: " + "; ".join(declared)] if declared else []))}
    return None


def fp16_only_target(rec: dict) -> bool:
    """True when the record's target has fp16 but no bf16 (Colab T4 / T4-HM, Kaggle T4x2: sm75)."""
    tgt = rec.get("target") if isinstance(rec.get("target"), dict) else {}
    tname = (((rec.get("cell") or {}).get("options") or {}).get("target") or {}).get("name") or tgt.get("name")
    if not tname:
        return False
    try:
        from targets import target_info  # noqa: PLC0415

        dt = target_info(tname).get("dtypes") or []
    except Exception:  # noqa: BLE001
        return False
    return "fp16" in dt and "bf16" not in dt


def cfg_mapped(a: dict, b: dict, ra: dict, rb: dict, card: Optional[dict]) -> Optional[str]:
    """When the card has a guidance_semantics trap, Studio's guidance and the baseline UI's cfg are different scales
    (FLUX.1 embedded guidance, Z-Image g = cfg - 1, true-CFG off = 1.0): the like-for-like pair is the card's own
    ``studio.gen.guidance`` against ``defaults.cfg``. Returns a note when the two resolved values are exactly that
    pair, else None (then cfg is compared as numbers)."""
    if not card or not any(gate_check_name(t.get("check")) == "settings" and t.get("check") == "guidance_semantics"
                           for t in card.get("traps") or []):
        return None
    want = {"studio": ((card.get("studio") or {}).get("gen") or {}).get("guidance"),
            "blineui": (card.get("defaults") or {}).get("cfg")}
    if None in want.values():
        return None
    got = {}
    for rec, r in ((a, ra), (b, rb)):
        st = (rec.get("arm") or {}).get("stack")
        if st in want:
            got[st] = r.get("cfg")
    if set(got) == set(want) and all(got[k] is not None and same_value(float(got[k]), float(want[k])) for k in want):
        return f"cfg mapped by the card's guidance_semantics: studio guidance {want['studio']} = baseline cfg {want['blineui']}"
    return None


def png_level_matches(observed: Any, level: Any) -> bool:
    """Is a read-back PNG level (an int, or a zlib FLEVEL class "a-b") consistent with a pinned level?"""
    if observed is None or level is None:
        return False
    if isinstance(observed, str) and "-" in observed:
        lo, hi = observed.split("-", 1)
        return lo.isdigit() and hi.isdigit() and int(lo) <= int(level) <= int(hi)
    return str(observed) == str(level)


def check_png(pa: dict, pb: dict, la: str, lb: str, waive: tuple = ()) -> Optional[dict]:
    """The png row for two parity blocks, None when neither carries PNG facts."""
    ga, gb = pa.get("png") or None, pb.get("png") or None
    if not ga and not gb:
        return None
    if not ga or not gb:
        return {"status": "info", "detail": f"PNG encode level unknown for {la if not ga else lb} "
                                            f"({la}: {(ga or {}).get('level')}, {lb}: {(gb or {}).get('level')})"}
    va, vb = ga.get("level"), gb.get("level")
    seen = f"{la}={va!r} {lb}={vb!r}"
    pin_a, pin_b = ga.get("pin") or {}, gb.get("pin") or {}
    if va is not None and va == vb and not (isinstance(va, str) and "-" in va):
        return _row(True, f"zlib level {seen}")
    if va is not None and va == vb:
        # one class on both sides ("2-5", "0-1") is not one level: decide on the levels the requests carried
        la_pin, lb_pin = pin_a.get("level"), pin_b.get("level")
        if la_pin is not None and lb_pin is not None and la_pin != lb_pin:
            return _row(False, f"PNG levels differ inside zlib class {va!r}: pinned {la_pin} vs {lb_pin}",
                        "png" in waive)
        if la_pin is None or lb_pin is None:
            return _row(None, f"PNG zlib class {seen} cannot tell the levels apart and a request carried no pin",
                        "png" in waive)
    # a pin the bytes contradict never passes
    if pin_a.get("pinned") and pin_b.get("pinned") and pin_a.get("level") is not None and \
            pin_a.get("level") == pin_b.get("level") and png_level_matches(va, pin_a["level"]) and \
            png_level_matches(vb, pin_b["level"]):
        return _row(True, f"pinned equal (level {pin_a.get('level')}: {pin_a.get('source')}; {pin_b.get('source')}), "
                          f"read back {seen}")
    if va is None or vb is None:
        return _row(None, f"PNG encode level unreadable: {seen}", "png" in waive)
    return _row(False, f"PNG zlib levels differ {seen} and not pinned equal ({la}: {pin_a.get('source')}; "
                       f"{lb}: {pin_b.get('source')}): client decode / server encode time moves between arms",
                "png" in waive)


def cache_problems(rec: dict) -> list:
    """Timed BlineUI requests that were (partly) served from cache, or whose execution count is unknown (no
    execution facts attached at all: progress feed down, request id mismatch, a node path that reports none)."""
    out = []
    bline = ((rec.get("arm") or {}).get("stack") or schema.stack_of(rec.get("backend"))) == "blineui" or \
        ((rec.get("cell") or {}).get("options") or {}).get("emulate") == "blineui"
    for i, r in enumerate(rec.get("requests") or []):
        if r.get("kind") not in ("new", "same"):
            continue
        c = r.get("bline")
        if c is None:
            if bline:
                out.append(f"request {i} ({r.get('kind')}): execution facts missing (cache defeat unproven)")
            continue
        if c.get("executed_nodes") is None:
            out.append(f"request {i} ({r.get('kind')}): execution count unknown (no progress feed)")
        elif c.get("executed_nodes") == 0:
            out.append(f"request {i} ({r.get('kind')}): 0 nodes executed (cache hit)")
        elif c.get("sampler_cached"):
            out.append(f"request {i} ({r.get('kind')}): sampler cached")
    return out


# ---------------------------------------------------------------------------------------------- plan gate
def plan_pairs(plan: dict) -> list:
    """Every parity pair plan.py scheduled: [{comparison, family, format, a, b, quality, waive}]."""
    out = []
    for cmp in plan.get("comparisons") or []:
        for pr in cmp.get("parity_pairs") or []:
            out.append({"comparison": cmp["id"], "family": cmp["family"], **pr})
    return out


def gate_plan(plan: dict, results: Path, write: bool = True) -> dict:
    """Run the gate on every planned pair whose two parity records exist under ``results`` (<tag>/record.json).
    {"pairs": [{..., "verdict", "reasons", "path"}], "void": [(comparison, format)], "pending": [...]}; each
    result is written to results/<a tag>/parity.json (report.py finds it there)."""
    results = Path(results)
    done, void, pending = [], [], []
    pairs = plan_pairs(plan)
    # a Studio probe paired with several baseline arms gets one result per pair (results/<a>/vs_<b>/parity.json):
    # one parity.json per Studio probe would keep only the last pair's verdict
    fan_out = {a for a in {pr["a"] for pr in pairs} if sum(1 for x in pairs if x["a"] == a
                                                              and x.get("expect") != "VOID") > 1}
    for pr in pairs:
        paths = [results / pr["a"] / "record.json", results / pr["b"] / "record.json"]
        neg = pr.get("expect") == "VOID"  # a negative control: a deliberately mismatched pair the gate must reject
        if not all(p.exists() for p in paths):
            if not neg:  # a negative control that never ran proves nothing, but blocks nothing either
                pending.append(pr)
            continue
        try:
            ra, rb = schema.load(paths[0]), schema.load(paths[1])
        except Exception as exc:  # noqa: BLE001 - an unreadable parity record voids the group
            res = {"verdict": "VOID", "reasons": [f"unreadable parity record: {exc}"], "checks": {}, "waived": [],
                   "pair": [pr["a"], pr["b"]], "group": {"family": pr["family"], "variant": pr["format"]}}
        else:
            try:
                res = check_pair(ra, rb, load_card(pr["family"]), bool(pr.get("quality")),
                                 tuple(pr.get("waive") or ()))
            except Exception as exc:  # noqa: BLE001 - a gate that cannot decide voids the group, never passes it
                res = {"verdict": "VOID", "reasons": [f"parity gate error: {type(exc).__name__}: {exc}"],
                       "checks": {}, "waived": [], "pair": [pr["a"], pr["b"]],
                       "group": {"family": pr["family"], "variant": pr["format"]}}
        res["comparison"] = pr["comparison"]
        name = "parity.json"
        if neg:
            # kept out of parity.json (report.parity_for takes the newest result of a group); a control the gate
            # passes means the gate cannot tell this pair apart: the group is VOID, fail closed
            res["negative_control"] = pr.get("negative_control") or True
            res["control_verdict"] = "rejected" if res["verdict"] != "ok" else "NOT_REJECTED"
            name = "parity_negctl.json"
        where = paths[0].parent / f"vs_{pr['b']}" if pr["a"] in fan_out and not neg else paths[0].parent
        if write:
            where.mkdir(parents = True, exist_ok = True)
            (where / name).write_text(schema.dumps(res))
        done.append({**pr, "verdict": res["verdict"], "reasons": res["reasons"],
                     "accepted": [x["id"] for x in res.get("accepted_differences") or []],
                     "path": str(where / name),
                     **({"control_verdict": res["control_verdict"]} if neg else {})})
        if (res["verdict"] == "ok") if neg else (res["verdict"] != "ok"):
            void.append((pr["comparison"], pr["format"]))
    return {"pairs": done, "void": void, "pending": pending,
            "quality": gate_quality(plan, results, write) if any(c.get("quality_pairs") for c in
                                                                 plan.get("comparisons") or []) else []}


def gate_quality(plan: dict, results: Path, write: bool = True) -> list:
    """The quality-cell pairs (plan.py "quality_cells": comparison["quality_pairs"]) through the same gate as quality
    pairs (shared noise, sigmas, passes, settings, size): results/<a>/vs_<b>/quality_parity.json. Informational for
    scheduling (a VOID quality pair never blocks a timed cell); score.py marks the LPIPS of a VOID pair."""
    out = []
    for cmp in plan.get("comparisons") or []:
        for pr in cmp.get("quality_pairs") or []:
            paths = [Path(results) / pr["a"] / "record.json", Path(results) / pr["b"] / "record.json"]
            row = {"comparison": cmp["id"], "family": cmp["family"], **pr}
            if not all(p.exists() for p in paths):
                out.append({**row, "verdict": "PENDING", "reasons": ["record missing"]})
                continue
            try:
                res = check_pair(schema.load(paths[0]), schema.load(paths[1]), load_card(cmp["family"]), True,
                                 tuple(pr.get("waive") or ()))
            except Exception as exc:  # noqa: BLE001 - a gate that cannot decide voids the pair
                res = {"verdict": "VOID", "reasons": [f"quality gate error: {type(exc).__name__}: {exc}"], "checks": {}}
            res.update({"comparison": cmp["id"], "vs": pr.get("vs")})
            where = paths[0].parent / f"vs_{pr['b']}"
            if write:
                where.mkdir(parents = True, exist_ok = True)
                (where / "quality_parity.json").write_text(schema.dumps(res))
            out.append({**row, "verdict": res["verdict"], "reasons": res.get("reasons") or [],
                        "path": str(where / "quality_parity.json")})
    return out


def blocked_groups(gate_result: dict, scheduled=None) -> list:
    """(comparison, format) groups whose timed cells must not run: VOID, and PENDING (a probe that never wrote its
    record: its download or process failed) -- no parity result is never a pass. ``scheduled``: probe tags this run
    will still execute; a pending pair waiting on one of them is decided after that probe's slot (vm_driver regates
    after every parity slot), so it is not blocked yet. Everything else pending blocks: a probe that ran in an earlier
    lease and failed, or one this run never schedules."""
    sched = set(scheduled or ())
    return list(gate_result["void"]) + [(p["comparison"], p["format"]) for p in gate_result["pending"]
                                        if not ({p.get("a"), p.get("b")} & sched)]


def gated_out(plan: dict, cell: dict, void: list) -> Optional[str]:
    """Why a timed / quality cell must not run: its (comparison, format) group failed the parity gate."""
    arm = (cell.get("options") or {}).get("arm") or {}
    key = (arm.get("comparison"), arm.get("format"))
    if arm.get("purpose") in ("trial", "parity") or key not in {tuple(v) for v in void}:
        return None
    if (cell.get("options") or {}).get("quality_cell"):
        return None  # a shared-noise quality cell carries its own gate (gate_quality on its pairs), never timing
    return (f"parity gate VOID or pending (no ok result) for {key[0]} / {key[1]}: no timing is spent on a pair "
            "that is not proven to compute the same thing")


def main() -> int:
    if "--plan" in sys.argv[1:]:
        return main_plan()
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--quality", action = "store_true", help = "a quality pair: require shared CPU fp32 noise")
    ap.add_argument("--family", default = None, help = "model card for expected_passes / traps (default: the cell's)")
    ap.add_argument("--waive", default = "", help = "comma list of checks to waive (printed in every report)")
    args = ap.parse_args()
    recs = []
    for d in (args.a, args.b):
        path = Path(d) / "record.json" if Path(d).is_dir() else Path(d)
        try:
            recs.append(schema.load(path))
        except Exception as exc:  # noqa: BLE001
            print(f"cannot read {path}: {exc}", file = sys.stderr)
            return 2
    card = load_card(args.family or family_of(recs[0]))
    res = check_pair(recs[0], recs[1], card, args.quality, tuple(w for w in args.waive.split(",") if w))
    out = (Path(args.a) if Path(args.a).is_dir() else Path(args.a).parent) / "parity.json"
    out.write_text(schema.dumps(res))
    for k, v in res["checks"].items():
        print(f"{v['status']:9s} {k:14s} {v['detail']}")
    print(f"parity {res['verdict']} -> {out}")
    return 0 if res["verdict"] == "ok" else 1


def main_plan() -> int:
    ap = argparse.ArgumentParser(description = "parity.py --plan PLAN.json --results DIR: gate every planned pair")
    ap.add_argument("--plan", required = True)
    ap.add_argument("--results", required = True)
    a = ap.parse_args()
    import json

    res = gate_plan(json.loads(Path(a.plan).read_text()), Path(a.results))
    for pr in res["pairs"]:
        print(f"{pr['verdict']:5s} {pr['comparison']} / {pr['format']}: {pr['a']} x {pr['b']}"
              + (f" (accepted: {pr['accepted']})" if pr["accepted"] else "")
              + (f" -- {'; '.join(pr['reasons'])[:300]}" if pr["reasons"] else ""))
    for pr in res["pending"]:
        print(f"PENDING {pr['comparison']} / {pr['format']}: records missing for {pr['a']} / {pr['b']}")
    for pr in res.get("quality") or []:
        print(f"quality {pr['verdict']:7s} {pr['comparison']} / {pr['format']} vs {pr.get('vs')}: {pr['a']} x {pr['b']}"
              + (f" -- {'; '.join(pr['reasons'])[:300]}" if pr.get("reasons") else ""))
    return 1 if res["void"] else (3 if res["pending"] else 0)


if __name__ == "__main__":
    raise SystemExit(main())
