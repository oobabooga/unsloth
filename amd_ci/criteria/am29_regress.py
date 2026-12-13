#!/usr/bin/env python3
"""Criteria (AM28): a merged GPU-path PR on ROCm, base (merge commit parent) vs head, regression mode.

Head is worse when any of:
  - a head cell failed / non-finite where the base trained
  - losses differ from the base beyond max(2e-3 relative, 3x the larger repeat spread) at any logged step
  - median step time (steps 3..N, median over repeats) slower than base by more than max(3 %, larger repeat spread)
  - peak allocated memory grew by more than max(32 MiB, 1 %)
  - a test of the PR's files fails at head while it passed (or did not exist) at base
  - gguf: a forced int8 cell fails at head where the base ran it, or its losses leave the base's
Gates (INCONCLUSIVE on a miss): both states ran on a ROCm GPU, imported their own unsloth, the base trained, and
the change's path ran at head (pg: PrefixGrouper extractions under micro-batch scoring; resume: sampler wrapped
and a resumed epoch ran; rloo: eval rollouts scored; bf16: resume ran with bf16 adapters; gguf: default cells
trained, int8 route reported).
"""
from __future__ import annotations

import math
import statistics

TITLE = "AM29: merged GPU-path PR on ROCm (#23333 adam: 2 GiB+ launcher key, controls, LoRA adamw_8bit), base vs head (loss parity, step time, peak memory, engagement)"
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


BIG = ("adamw32_env", "adamw8_env", "adamw32_groups")
SMALL = ("small8_pw", "small32_pw", "small8_mt", "small32_mt")


def _big_good(c):
    return c.get("ok") is True and c.get("n_differ_from_first") == 0 and c.get("n_unchanged") == 0 and all(
        v == 0 for k, v in c.items() if k.startswith("state_") and k.endswith("_n_differ_from_first"))


def _opt_problems(base, head):
    bad = []
    bo, ho = base.get("opt") or {}, head.get("opt") or {}
    for k in BIG:
        h = ho.get(k) or {}
        if not _big_good(h):
            bad.append(f"head large cell {k} wrong: differ={h.get('n_differ_from_first')} unchanged={h.get('n_unchanged')} {str(h.get('error') or '')[:200]}")
    for k in SMALL:
        b, h = bo.get(k) or {}, ho.get(k) or {}
        if b.get("ok") and not (h.get("ok") and h.get("finite")):
            bad.append(f"head control {k} failed: {str(h.get('error'))[:200]}")
        elif b.get("ok") and b.get("sha") != h.get("sha"):
            bad.append(f"control {k} not bitwise: base {str(b.get('sha'))[:12]} head {str(h.get('sha'))[:12]}")
    return bad


def opt_table(obs):
    rows = ["| state | opt cell | ok | storage bytes | differ / unchanged | states differ | launchers small->big | key lens | sha | error |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for k, c in ((obs.get(name) or {}).get("opt") or {}).items():
            sd = {kk[6:-20]: v for kk, v in c.items() if kk.startswith("state_") and kk.endswith("_n_differ_from_first")}
            rows.append(f"| {name} | {k} | {c.get('ok')} | {c.get('big_storage_bytes', '')} | {c.get('n_differ_from_first', '')} / {c.get('n_unchanged', '')} | "
                        f"{sd or ''} | {c.get('launchers_after_small', '')}->{c.get('launchers_after_big', c.get('launchers', ''))} | {c.get('key_lens')} | "
                        f"{str(c.get('sha') or '')[:12]} | {' '.join(str(c.get('error') or '').split())[:160]} |")
    b = (obs.get("base") or {}).get("opt") or {}
    shown = [k for k in BIG if b.get(k, {}).get("ok") and not _big_good(b[k])]
    rows.append("")
    rows.append(f"- base shows the 2 GiB+ defect in: {shown or 'none'}")
    return "\n".join(rows)


def _engaged(item, o):
    c = _cells(o).get("r0") or {}
    e = c.get("engage") or {}
    if item == "adam":
        big = {k: (o.get("opt") or {}).get(k) or {} for k in BIG}
        ok = (bool(e.get("launchers")) and e.get("hip_flag") is True
              and all(c.get("ok") and c.get("launchers_after_big", 0) > c.get("launchers_after_small", 0) for c in big.values()))
        return ok, (f"train {e.get('optimizer')} launchers={e.get('launchers')} key_lens={e.get('key_lens')} hip={e.get('hip_flag')}; big "
                    + str({k: (c.get("launchers_after_small"), c.get("launchers_after_big"), str(c.get("error") or "")[:80]) for k, c in big.items()}))[:600]
    if item == "pg":
        return bool(e.get("pg_extract_calls")) and bool(e.get("micro_batch_scored")) and not e.get("pg_nograd_disabled"), str(e)[:400]
    if item == "resume":
        return bool(e.get("sampler_has_set_epoch")) and bool(e.get("resumed_order")), str(e)[:400]
    if item == "rloo":
        return bool(e.get("eval_scorings")), str(e)[:400]
    if item == "bf16":
        return bool(e.get("lora_params")) and e.get("lora_dtypes_before") == ["torch.bfloat16"], str(e)[:400]
    if item == "gguf":
        cs = o.get("cells") or {}
        return _ok(c), "int8 forced: " + str({k: ((cs.get(k) or {}).get("stage"), (cs.get(k) or {}).get("engage"), str((cs.get(k) or {}).get("error"))[:160]) for k in ("i8", "i8t", "dflt_t")})[:600]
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
        pass
    if True:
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
        if not _ok(c) and base_ok:
            bad.append(f"head {k} failed: stage {c.get('stage')} {str(c.get('error'))[:300]}")
    bad += _test_regressions(base, head)
    if item == "adam":
        bad += _opt_problems(base, head)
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
    if item == "gguf":
        for k in ("i8", "i8t", "dflt_t"):
            bc_, hc_ = (base.get("cells") or {}).get(k) or {}, (head.get("cells") or {}).get(k) or {}
            if _ok(bc_) and not _ok(hc_):
                bad.append(f"head {k} failed where base trained: {str(hc_.get('error'))[:300]}")
            elif _ok(bc_) and _ok(hc_):
                bl, hl = _losses(bc_), _losses(hc_)
                for s_, x in sorted(bl.items()):
                    y = hl.get(s_)
                    if y is None or abs(y - x) > max(LOSS_RTOL * abs(x), tol_abs):
                        bad.append(f"head {k} step {s_} loss {y} vs base {x}")
                        break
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
            eng = c.get("engage") or c.get("engage_partial") or ""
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
    if _item(obs) == "adam":
        lines += ["", opt_table(obs)]
    return "\n".join(lines)
