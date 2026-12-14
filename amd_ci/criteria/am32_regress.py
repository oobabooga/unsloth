#!/usr/bin/env python3
"""Criteria (AM32): a merged GPU-path PR on ROCm, base (merge commit parent) vs head (merge commit), regression mode.

Items: autofit (unsloth #23471), gguf (#23472), qat (#23456), muon8 (#23440), rloo (#23453), grpo_ent (unsloth-zoo
#3740), glm5 (unsloth-zoo #3733). Cells record shas (bitwise), nums (within tolerance), fix (the PR's intended
change, reported only), head_checks (the PR's claim at head), step_s_med, peak_alloc_mib.

Head is worse when any of:
  - a head cell or sub-flow failed where the base ran it
  - a sha differs from the base while the base repeats agree among themselves
  - a num differs from the base r0 beyond max(2e-3 relative, 1e-5, 3x the larger repeat spread)
  - a head_check true at the base is false at the head
  - a test of the PR's files fails at head while it passed (or did not exist) at base
  - median step time slower than base by more than max(5 %, larger repeat spread); peak allocated memory grew by
    more than max(32 MiB, 2 %)
A head_check false at both states (the PR's claim does not hold on this GPU) is listed in the table, not judged.
Gates (INCONCLUSIVE on a miss): ROCm GPU in both states, each state imported its own package (unsloth, or
unsloth_zoo for the zoo items), the base ran, and the head recorded the changed path (engaged_ok).
"""
from __future__ import annotations

import math
import statistics

TITLE = "AM32: merged GPU-path PRs on ROCm (unsloth #23471 #23472 #23456 #23440 #23453, zoo #3740 #3733), base vs head"
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "multi_gpu", "nvidia", "windows"]
NUM_RTOL = 2e-3
NUM_ATOL = 1e-5
TIME_FLOOR = 0.05
ZOO_ITEMS = ("glm5", "grpo_ent")


def _cells(o):
    return {k: c for k, c in ((o or {}).get("cells") or {}).items() if k.startswith("r")}


def _ok(c):
    return c.get("stage") == "done"


def _item(obs):
    return (obs.get("head") or obs.get("base") or {}).get("item")


def _time(o):
    meds = [c.get("step_s_med") for c in _cells(o).values() if _ok(c) and c.get("step_s_med")]
    return (statistics.median(meds), max(meds) - min(meds), meds) if meds else (None, None, [])


def _peak(o):
    ps = [c.get("peak_alloc_mib") for c in _cells(o).values() if _ok(c) and c.get("peak_alloc_mib") is not None]
    return (max(ps), ps) if ps else (None, [])


def _num_spread(o, key):
    vals = [c.get("nums", {}).get(key) for c in _cells(o).values() if _ok(c)]
    vals = [v for v in vals if isinstance(v, (int, float)) and math.isfinite(v)]
    return max(vals) - min(vals) if len(vals) > 1 else 0.0


def _gpu(o):
    c = next(iter(_cells(o).values()), {}) or {}
    v = c.get("versions") or {}
    return bool(v.get("hip")) and bool(v.get("device")), f"hip {v.get('hip')} {v.get('device')} {v.get('arch')}"


def gates(obs):
    out = []
    item = _item(obs)
    key = "unsloth_zoo_file" if item in ZOO_ITEMS else "unsloth_file"
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ok, ev = _gpu(o)
        out.append((f"{name} ran on a ROCm GPU", ok, ev))
        c = next(iter(_cells(o).values()), {}) or {}
        uf, ck = str(c.get(key) or "").replace("\\", "/"), str(o.get("checkout") or "").replace("\\", "/")
        out.append((f"{name} cell imported its own {key[:-5]}", bool(uf) and bool(ck) and uf.lower().startswith(ck.lower()),
                    uf or str(c.get("error"))[:300]))
    b = obs.get("base") or {}
    good = [k for k, c in _cells(b).items() if _ok(c)]
    out.append(("base ran (reference exists)", bool(good),
                str({k: (c.get("stage"), str(c.get("error"))[:200]) for k, c in _cells(b).items()})[:600]))
    h0 = _cells(obs.get("head") or {}).get("r0") or {}
    out.append((f"head recorded the changed path ({item})", bool(h0.get("engaged_ok")), str(h0.get("engage"))[:600]))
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
    bad = []
    bcs, hcs = _cells(base), _cells(head)
    bgood = [c for c in bcs.values() if _ok(c)]
    for k, c in hcs.items():
        if not _ok(c) and bgood:
            bad.append(f"head {k} failed: stage {c.get('stage')} {str(c.get('error'))[:300]}")
    berr = set().union(*[set((c.get("errors") or {})) for c in bgood]) if bgood else set()
    for k, c in hcs.items():
        for sub, e in (c.get("errors") or {}).items():
            if sub not in berr:
                bad.append(f"head {k} sub-flow {sub} failed (base ran it): {e[:300]}")
    bad += _test_regressions(base, head)
    b0 = next((c for c in bgood), None)
    if b0 is None:
        return bad
    # shas
    for key, ref in (b0.get("shas") or {}).items():
        bvals = {(c.get("shas") or {}).get(key) for c in bgood}
        if len(bvals) != 1 or ref is None:
            continue
        for k, c in hcs.items():
            if _ok(c) and key in (c.get("shas") or {}) and c["shas"][key] != ref:
                bad.append(f"{key} not bitwise: head {k} {c['shas'][key]} vs base {ref}")
    # nums
    for key, x in (b0.get("nums") or {}).items():
        if not isinstance(x, (int, float)):
            continue
        tol = max(NUM_RTOL * abs(x), NUM_ATOL, 3 * max(_num_spread(base, key), _num_spread(head, key)))
        for k, c in hcs.items():
            if not _ok(c):
                continue
            y = (c.get("nums") or {}).get(key)
            if y is None:
                bad.append(f"{key}: missing at head {k} (base {x})")
            elif not (isinstance(y, (int, float)) and (math.isfinite(y) or not math.isfinite(x)) and
                      (abs(y - x) <= tol if math.isfinite(x) else True)):
                bad.append(f"{key}: head {k} {y} vs base {x} (tol {tol:.3g})")
    # head checks that held at base
    for key, v in (b0.get("head_checks") or {}).items():
        if v is True:
            for k, c in hcs.items():
                if _ok(c) and (c.get("head_checks") or {}).get(key) is False:
                    bad.append(f"{key}: true at base, false at head {k}")
    bt, bsp, _ = _time(base)
    ht, hsp, _ = _time(head)
    if bt and ht and ht - bt > max(TIME_FLOOR * bt, bsp or 0, hsp or 0):
        bad.append(f"step time head {ht:.4f}s vs base {bt:.4f}s (spread base {bsp:.4f} head {hsp:.4f})")
    bp, _ = _peak(base)
    hp, _ = _peak(head)
    if bp and hp and hp - bp > max(32.0, 0.02 * bp):
        bad.append(f"peak alloc head {hp:.0f} MiB vs base {bp:.0f} MiB")
    return bad


def head_is_worse(base, head):
    p = problems(base, head)
    return (bool(p), "; ".join(p) if p else "shas bitwise, numbers within tolerance, head checks kept, tests no worse, step time and peak within spread")


def _fmt(xs, f = "{:.4f}"):
    return "[" + ", ".join(f.format(x) for x in xs) + "]"


def table(obs):
    lines = ["| state | cell | stage | shas | nums (first 6) | step s med | peak MiB | engaged | errors |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for k, c in _cells(obs.get(name)).items():
            nums = list((c.get("nums") or {}).items())[:6]
            lines.append(f"| {name} | {k} | {c.get('stage')} | {str(c.get('shas'))[:300]} | "
                         f"{', '.join(f'{a}={b:.6g}' if isinstance(b, (int, float)) else f'{a}={b}' for a, b in nums)} | "
                         f"{c.get('step_s_med')} | {c.get('peak_alloc_mib')} | {c.get('engaged_ok')} | "
                         f"{' '.join(str(c.get('error') or c.get('errors') or '').split())[:300]} |")
    b, h = obs.get("base") or {}, obs.get("head") or {}
    bt, bsp, bm = _time(b)
    ht, hsp, hm = _time(h)
    lines += ["", f"- step time median of repeat medians: base {bt} {_fmt(bm)} | head {ht} {_fmt(hm)}",
              f"- peak alloc (max over repeats): base {_peak(b)} | head {_peak(h)}"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        r0 = _cells(o).get("r0") or {}
        lines.append(f"- {name} fix: {str(r0.get('fix'))[:1200]}")
        lines.append(f"- {name} head_checks: {r0.get('head_checks')}")
        lines.append(f"- {name} engage: {str(r0.get('engage'))[:1200]}")
        t = o.get("test") or {}
        cs = t.get("cases") or {}
        counts = {}
        for c in cs.values():
            counts[c["outcome"]] = counts.get(c["outcome"], 0) + 1
        fails = [f"{x.split('::')[-1]}" for x, c in cs.items() if c["outcome"] in ("failed", "error")]
        lines.append(f"- {name} tests `{t.get('file')}` rc={t.get('rc')} carried={t.get('carried_from_head')} {counts} failing: {fails[:20]}")
        lines.append(f"- {name} versions: {r0.get('versions')}")
    hc = (_cells(h).get("r0") or {}).get("head_checks") or {}
    bc = (_cells(b).get("r0") or {}).get("head_checks") or {}
    claim = [k for k, v in hc.items() if v is False]
    lines.append(f"- PR claim not holding at head on this GPU: {claim or 'none'} (base: {[k for k, v in bc.items() if v is False]})")
    if b and h:
        p = problems(b, h)
        lines += ["", "Head problems: " + ("; ".join(p) if p else "none")]
    return "\n".join(lines)
