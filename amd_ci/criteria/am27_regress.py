#!/usr/bin/env python3
"""Criteria (AM27): a merged training change on ROCm, base (merge commit parent) vs head, regression mode.

Head is worse when any of:
  - a head cell failed / non-finite where the base trained
  - losses differ from the base beyond max(2e-3 relative, 3x the base's own repeat spread) at any logged step
  - median step time (steps 3..N, median over repeats) is slower than base by more than
    max(3 %, the larger repeat spread of the two states)
  - peak allocated memory grew by more than max(32 MiB, 1 %)
  - a test of the PR's file fails at head while it passed (or did not exist) at base
  - an item micro check (fp8 / int4 pure functions) is not bitwise equal base vs head
Gates (INCONCLUSIVE on a miss): both states ran on a ROCm GPU, imported their own unsloth, the base trained, and the
change's path ran at head (engagement: distill CE without grad, fp8 scratch fast path taken, int4 row blocks taken,
gguf second load kept a registered attention; muon has no single GPU engagement and is reported as such).
"""
from __future__ import annotations

import math
import statistics

TITLE = "AM27: merged training change on ROCm, base vs head (loss parity, step time, peak memory, engagement)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "multi_gpu", "nvidia", "windows"]
LOSS_RTOL = 2e-3
TIME_FLOOR = 0.03


def _cells(o, timed_only = True):
    cs = (o or {}).get("cells") or {}
    return {k: c for k, c in cs.items() if not timed_only or k.startswith("r")}


def _ok(c):
    return c.get("stage") == "done" and c.get("finite_losses")


def _losses(c):
    return {int(k): v for k, v in (c.get("losses") or {}).items()}


def _item(obs):
    return (obs.get("head") or obs.get("base") or {}).get("item")


def _time(o):
    meds = [c.get("step_s_med") for c in _cells(o).values() if _ok(c) and c.get("step_s_med")]
    if not meds:
        return None, None, []
    return statistics.median(meds), (max(meds) - min(meds)), meds


def _peak(o):
    ps = [c.get("peak_alloc_mib") for c in _cells(o).values() if _ok(c) and c.get("peak_alloc_mib") is not None]
    return (max(ps), ps) if ps else (None, [])


def _loss_spread(o):
    ls = [_losses(c) for c in _cells(o).values() if _ok(c)]
    worst = 0.0
    for s in (ls[0] if ls else {}):
        vals = [x.get(s) for x in ls if x.get(s) is not None]
        if len(vals) > 1:
            worst = max(worst, max(vals) - min(vals))
    return worst


def _engaged(item, o):
    c = _cells(o).get("r0") or {}
    if item == "distill":
        e = c.get("engage") or {}
        return bool(e.get("ce_calls")) and e.get("ce_calls_grad_off") == e.get("ce_calls"), str(e) + " " + str(
            {k: (c.get("distill_stats") or {}).get(k) for k in ("steps", "fused", "dense")})
    if item == "fp8":
        e = c.get("engage") or {}
        return bool(e.get("fast_path_taken")), str(e)
    if item == "int4":
        m = c.get("micro") or {}
        return bool(m.get("row_block_empty_like")), str({k: m.get(k) for k in ("row_block_empty_like", "w_shape", "peak_delta_mib", "quantizer")}) + f" lm_head fq {c.get('lm_head_fake_quantized')}"
    if item == "gguf":
        ld = c.get("loads") or []
        ok = len(ld) == 2 and all(x.get("registered") is True and x.get("forward_finite") for x in ld)
        return ok, str(ld)[:400]
    if item == "actq":
        e = c.get("engage") or {}
        return bool(e.get("merged_adapter_grad")) and bool(e.get("exact_lora_forward")), str(e) + " " + str(c.get("merged_stats"))[:200]
    if item == "vocabft":
        f = (o.get("cells") or {}).get("forced") or {}
        e = f.get("engage") or {}
        d = e.get("recompute_decisions") or {}
        return bool(d.get("true")), f"forced {d}; default r0 {(c.get('engage') or {}).get('recompute_decisions')}"
    if item == "muon":
        return True, f"optimizer {c.get('optimizer')} (single GPU: distributed_ns not reachable, no engagement to show)"
    return False, "unknown item"


def _gpu(o):
    c = next(iter(_cells(o).values()), {}) or {}
    v = c.get("versions") or {}
    return bool(v.get("hip")) and not str(v.get("device", "")).startswith("ERR"), f"hip {v.get('hip')} {v.get('device')} {v.get('arch')}"


def gates(obs):
    out = []
    item = _item(obs)
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ok, ev = _gpu(o)
        out.append((f"{name} ran on a ROCm GPU", ok, ev))
        c = next(iter(_cells(o).values()), {}) or {}
        uf, ck = str(c.get("unsloth_file") or "").replace("\\", "/"), str(o.get("checkout") or "").replace("\\", "/")
        out.append((f"{name} cell imported its own unsloth", bool(uf) and bool(ck) and uf.startswith(ck), uf or str(c.get("error"))[:300]))
    b = obs.get("base") or {}
    good = [k for k, c in _cells(b).items() if _ok(c)]
    if item == "gguf":
        # The base may legitimately fail the repeated load (the defect #23209 fixes): its cells are evidence, not a gate.
        out.append(("base gguf cell ran (any outcome)", bool(_cells(b)), str({k: (c.get("stage"), str(c.get("error"))[:200]) for k, c in _cells(b).items()})[:500]))
    else:
        out.append(("base trained (reference exists)", bool(good),
                    str({k: (c.get("stage"), str(c.get("error"))[:200]) for k, c in _cells(b).items()})[:600]))
    ok, ev = _engaged(item, obs.get("head") or {})
    out.append((f"head engaged the changed path ({item})", ok, ev))
    return out


def _test_regressions(base, head):
    bc = ((base.get("test") or {}).get("cases")) or {}
    hc = ((head.get("test") or {}).get("cases")) or {}
    bad = []
    for t, c in hc.items():
        if c.get("outcome") in ("failed", "error") and (bc.get(t) or {}).get("outcome") not in ("failed", "error"):
            bad.append(f"test {t.split('::')[-1]} {c.get('outcome')} at head: {' '.join(c.get('message', '').split())[:200]}")
    return bad


def problems(base, head):
    item = head.get("item")
    bad = []
    bcs, hcs = _cells(base), _cells(head)
    base_ok = any(_ok(c) for c in bcs.values())
    for k, c in hcs.items():
        if not _ok(c) and (base_ok or item == "gguf"):
            bad.append(f"head {k} failed: stage {c.get('stage')} {str(c.get('error'))[:300]}")
    bad += _test_regressions(base, head)
    if item == "gguf" and not base_ok:
        return bad  # base cannot train (the defect): only head health and tests are judged
    ref = _losses((bcs.get("r0") or {}))
    tol_abs = 3 * max(_loss_spread(base), _loss_spread(head))
    for k, c in hcs.items():
        hl = _losses(c)
        for s, x in sorted(ref.items()):
            y = hl.get(s)
            if y is None or not math.isfinite(y) or abs(y - x) > max(LOSS_RTOL * abs(x), tol_abs):
                bad.append(f"head {k} step {s} loss {y} vs base r0 {x}")
                break
    bt, bsp, _ = _time(base)
    ht, hsp, _ = _time(head)
    if bt and ht and ht - bt > max(TIME_FLOOR * bt, bsp or 0, hsp or 0):
        bad.append(f"step time head {ht:.4f}s vs base {bt:.4f}s (spread base {bsp:.4f} head {hsp:.4f})")
    bp, _ = _peak(base)
    hp, _ = _peak(head)
    if bp and hp and hp - bp > max(32.0, 0.01 * bp):
        bad.append(f"peak alloc head {hp:.0f} MiB vs base {bp:.0f} MiB")
    if item == "vocabft":
        hf = (head.get("cells") or {}).get("forced") or {}
        if not _ok(hf):
            bad.append(f"head forced recompute cell failed: {str(hf.get('error'))[:300]}")
        else:
            hl = _losses(hf)
            for s, x in sorted(ref.items()):
                y = hl.get(s)
                if y is None or abs(y - x) > max(LOSS_RTOL * abs(x), tol_abs):
                    bad.append(f"head forced step {s} loss {y} vs base r0 {x}")
                    break
            if hp and hf.get("peak_alloc_mib") and hf["peak_alloc_mib"] > hp + 32:
                bad.append(f"forced recompute peak {hf['peak_alloc_mib']:.0f} MiB above default {hp:.0f} MiB")
    bm, hm = (bcs.get("r0") or {}).get("micro"), (hcs.get("r0") or {}).get("micro")
    if bm and hm and bm.get("sha") != hm.get("sha"):
        bad.append(f"micro output not bitwise equal: base {bm.get('sha')} head {hm.get('sha')}")
    return bad


def head_is_worse(base, head):
    p = problems(base, head)
    return (bool(p), "; ".join(p) if p else "losses within tolerance, step time within spread, peak not higher, tests and micro checks no worse")


def _fmt(xs, f = "{:.4f}"):
    return "[" + ", ".join(f.format(x) for x in xs) + "]"


def table(obs):
    lines = ["| state | cell | stage | losses s1/s3/sN | step s med | peak alloc MiB | peak reserved MiB | engage / micro | error |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for k, c in _cells(obs.get(name), timed_only = False).items():
            ls = _losses(c)
            keys = sorted(ls)
            lv = "/".join(f"{ls[s]:.5f}" for s in (keys[:1] + keys[2:3] + keys[-1:])) if keys else "-"
            eng = c.get("engage") or c.get("micro") or c.get("loads") or c.get("memo_stats") or ""
            lines.append(f"| {name} | {k} | {c.get('stage')} | {lv} | {c.get('step_s_med')} | {c.get('peak_alloc_mib')} | "
                         f"{c.get('peak_reserved_mib')} | {str(eng)[:260]} | {' '.join(str(c.get('error') or '').split())[:200]} |")
    b, h = obs.get("base") or {}, obs.get("head") or {}
    bt, bsp, bm = _time(b)
    ht, hsp, hm = _time(h)
    lines += ["", f"- step time median of repeat medians: base {bt} {_fmt(bm)} | head {ht} {_fmt(hm)}",
              f"- peak alloc (max over repeats): base {_peak(b)} | head {_peak(h)}",
              f"- loss spread within state: base {_loss_spread(b):.2e} head {_loss_spread(h):.2e}"]
    for name in ("base", "head"):
        t = (obs.get(name) or {}).get("test") or {}
        cs = t.get("cases") or {}
        counts = {}
        for c in cs.values():
            counts[c["outcome"]] = counts.get(c["outcome"], 0) + 1
        fails = [f"{x.split('::')[-1]}" for x, c in cs.items() if c["outcome"] in ("failed", "error")]
        lines.append(f"- {name} tests `{t.get('file')}` rc={t.get('rc')} {counts} failing: {fails[:12]}")
        v = (next(iter(_cells(obs.get(name)).values()), {}) or {}).get("versions") or {}
        lines.append(f"- {name} versions: {v}")
    if b and h:
        p = problems(b, h)
        lines += ["", "Head problems: " + ("; ".join(p) if p else "none")]
    return "\n".join(lines)
