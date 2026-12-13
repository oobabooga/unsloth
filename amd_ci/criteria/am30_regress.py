#!/usr/bin/env python3
"""Criteria (AM30): a merged GPU-path PR on ROCm, base (merge commit parent) vs head, regression mode.

Items: clip (#23326 deferred clip fold, must stay off on ROCm), int8 (#23382 int8 LoRA epilogue), decode_a /
decode_b (#23392 decode graphs), inkling (#23349 Inkling 2 flex).

Head is worse when any of:
  - a head cell failed / non-finite where the base ran
  - losses differ from the base beyond max(2e-3 relative, 3x the larger repeat spread) at any logged step
  - clip / int8 (int8 path refused): LoRA weights after training not bitwise equal to the base while the base
    repeats are bitwise equal among themselves; clip: any clip multiply deferred on ROCm; optimizer control sha
  - median step time slower than base by more than max(3 %, larger repeat spread); peak allocated memory grew by
    more than max(32 MiB, 1 %)
  - a test of the PR's files fails at head while it passed (or did not exist) at base
  - decode: generated tokens differ from the base, or graph decode differs from eager decode at head
  - inkling: auto mode takes flex on ROCm at head, auto logits differ from the base, a forced flex cell the base
    ran fails at head or leaves eager by more than 1e-3 relative
Gates (INCONCLUSIVE on a miss): ROCm GPU in both states, each state imported its own unsloth, the base ran, and the
head recorded the changed path's switch (clip: defer gate + counters; int8: fused-epilogue entry + device support
reason, fused launches when supported; decode: graph backend flag + stats; inkling: auto and forced cells).
"""
from __future__ import annotations

import math
import statistics

TITLE = "AM30: merged GPU-path PRs on ROCm (#23326 clip fold, #23382 int8 epilogue, #23392 decode graphs, #23349 Inkling 2 flex), base vs head"
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "multi_gpu", "nvidia", "windows"]
LOSS_RTOL = 2e-3
TIME_FLOOR = 0.03


def _cells(o):
    return {k: c for k, c in ((o or {}).get("cells") or {}).items() if k.startswith("r")}


def _ok(c):
    return c.get("stage") == "done" and c.get("finite_losses", True)


def _losses(c):
    return {int(k): v for k, v in (c.get("losses") or {}).items()}


def _item(obs):
    return (obs.get("head") or obs.get("base") or {}).get("item")


def _time(o):
    meds = [c.get("step_s_med") for c in _cells(o).values() if _ok(c) and c.get("step_s_med")]
    return (statistics.median(meds), max(meds) - min(meds), meds) if meds else (None, None, [])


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


def _eng(o):
    c = _cells(o).get("r0") or {}
    return c.get("engage") or c.get("engage_partial") or {}


def _int8_supported(o):
    return "supported_reason" in _eng(o) and _eng(o).get("supported_reason") is None


def _engaged(item, o):
    e = _eng(o)
    c = _cells(o).get("r0") or {}
    if item == "clip":
        # The changed code runs in own_8bit's multi-tensor route (launchers, steps) on every host. The defer gate and
        # counters live in the bitsandbytes stand-in, loaded only without a working bitsandbytes: when it is loaded
        # they must be recorded; with a real bitsandbytes (Studio installs) the deferral cannot be reached.
        stand_in = "bnb_shim" in str(e.get("bnb_file") or "").replace("\\", "/")
        ok = (e.get("launchers") or 0) > 0 and str(e.get("multi_tensor_steps")) not in ("None", "0", "") and (
            not stand_in or (e.get("defer_gate_present") is True and e.get("clip_deferred") is not None))
        return ok, str({k: e.get(k) for k in ("optimizer", "bnb_file", "defer_gate_present", "defer_wanted", "clip_deferred",
                                              "clip_folded", "clip_patched", "clip_fn", "launchers")})[:600]
    if item == "int8":
        st = e.get("stats") or {}
        ok = e.get("has_fused_lora") is True and "supported_reason" in e
        if ok and e.get("supported_reason") is None:
            ok = (st.get("fwd_fused_lora") or 0) > 0
        return ok, str({k: e.get(k) for k in ("supported_reason", "has_fused_lora", "stats", "states", "classes")})[:600]
    if item == "decode_a":
        return "GG_backend_available" in e and c.get("tokens_sha") is not None, str(e)[:600]
    if item == "decode_b":
        return c.get("tokens_default") is not None and c.get("tokens_forced") is not None, str(e)[:600]
    if item == "inkling":
        ink = c.get("inkling") or {}
        return len(ink) == 4, str(e)[:600]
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
    out.append(("base ran (reference exists)", bool(good),
                str({k: (c.get("stage"), str(c.get("error"))[:200]) for k, c in _cells(b).items()})[:600]))
    ok, ev = _engaged(item, obs.get("head") or {})
    out.append((f"head recorded the changed path's switch ({item})", ok, ev))
    return out


def _test_regressions(base, head):
    bc = ((base.get("test") or {}).get("cases")) or {}
    hc = ((head.get("test") or {}).get("cases")) or {}
    bad = []
    for t, c in hc.items():
        if c.get("outcome") in ("failed", "error") and (bc.get(t) or {}).get("outcome") not in ("failed", "error"):
            bad.append(f"test {t.split('::')[-1]} {c.get('outcome')} at head: {' '.join(c.get('message', '').split())[:200]}")
    return bad


def _sha_problems(base, head, key, label):
    bshas = {c.get(key) for c in _cells(base).values() if _ok(c)}
    if len(bshas) != 1 or None in bshas:
        return []  # base not deterministic: loss tolerance only
    ref = next(iter(bshas))
    return [f"{label} {k}: head {str(c.get(key))[:12]} vs base {str(ref)[:12]}" for k, c in _cells(head).items()
            if _ok(c) and c.get(key) != ref]


def problems(base, head):
    item = head.get("item")
    bad = []
    bcs, hcs = _cells(base), _cells(head)
    base_ok = any(_ok(c) for c in bcs.values())
    for k, c in hcs.items():
        if not _ok(c) and base_ok:
            bad.append(f"head {k} failed: stage {c.get('stage')} {str(c.get('error'))[:300]}")
    bad += _test_regressions(base, head)
    ref = _losses(bcs.get("r0") or {})
    tol_abs = 3 * max(_loss_spread(base), _loss_spread(head))
    for k, c in hcs.items():
        if not _ok(c):
            continue
        hl = _losses(c)
        for s, x in sorted(ref.items()):
            y = hl.get(s)
            if y is None or not math.isfinite(y) or abs(y - x) > max(LOSS_RTOL * abs(x), tol_abs):
                bad.append(f"head {k} step {s} loss {y} vs base r0 {x}")
                break
    if item == "clip":
        bad += _sha_problems(base, head, "lora_sha", "LoRA weights not bitwise")
        e = _eng(head)
        if e.get("clip_deferred"):
            bad.append(f"clip multiply deferred on ROCm: {e.get('clip_deferred')} (folded {e.get('clip_folded')})")
        bo, ho = base.get("opt") or {}, head.get("opt") or {}
        for k, b in bo.items():
            h = ho.get(k) or {}
            if b.get("ok") and not h.get("ok"):
                bad.append(f"head control {k} failed: {str(h.get('error'))[:200]}")
            elif b.get("ok") and b.get("sha") != h.get("sha"):
                bad.append(f"control {k} not bitwise: base {str(b.get('sha'))[:12]} head {str(h.get('sha'))[:12]}")
    if item == "int8" and not _int8_supported(head):
        bad += _sha_problems(base, head, "lora_sha", "LoRA weights not bitwise (int8 refused)")
    if item in ("clip", "int8"):
        bt, bsp, _ = _time(base)
        ht, hsp, _ = _time(head)
        if bt and ht and ht - bt > max(TIME_FLOOR * bt, bsp or 0, hsp or 0):
            bad.append(f"step time head {ht:.4f}s vs base {bt:.4f}s (spread base {bsp:.4f} head {hsp:.4f})")
        bp, _ = _peak(base)
        hp, _ = _peak(head)
        if bp and hp and hp - bp > max(32.0, 0.01 * bp):
            bad.append(f"peak alloc head {hp:.0f} MiB vs base {bp:.0f} MiB")
    if item == "decode_a":
        b0, h0 = bcs.get("r0") or {}, hcs.get("r0") or {}
        if _ok(b0) and _ok(h0) and b0.get("tokens_sha") != h0.get("tokens_sha"):
            bad.append(f"greedy tokens differ: base {b0.get('tokens_sha')} head {h0.get('tokens_sha')}")
    if item == "decode_b":
        b0, h0 = bcs.get("r0") or {}, hcs.get("r0") or {}
        for tag in ("default", "forced"):
            bt_, ht_ = b0.get(f"tokens_{tag}") or {}, h0.get(f"tokens_{tag}") or {}
            if ht_ and not ht_.get("equal"):
                bad.append(f"{tag}: head graph decode != eager decode ({ht_.get('stats')})")
            if bt_ and ht_ and (bt_.get("eager_sha") != ht_.get("eager_sha") or bt_.get("graph_sha") != ht_.get("graph_sha")):
                bad.append(f"{tag}: tokens differ base vs head (eager {bt_.get('eager_sha', '')[:12]}/{ht_.get('eager_sha', '')[:12]}, "
                           f"graph {bt_.get('graph_sha', '')[:12]}/{ht_.get('graph_sha', '')[:12]})")
    if item == "inkling":
        bi, hi = (bcs.get("r0") or {}).get("inkling") or {}, (hcs.get("r0") or {}).get("inkling") or {}
        for tag, h in hi.items():
            b = bi.get(tag) or {}
            if b.get("ok") and not h.get("ok"):
                bad.append(f"inkling {tag} failed at head: {str(h.get('error'))[:200]}")
            if tag.endswith("_auto"):
                if h.get("enabled"):
                    bad.append(f"inkling {tag}: auto mode took flex on ROCm at head")
                if b.get("ok") and h.get("ok") and b.get("logits_sha") != h.get("logits_sha"):
                    bad.append(f"inkling {tag}: eager logits differ base vs head")
            else:
                if b.get("enabled") and not h.get("enabled"):
                    bad.append(f"inkling {tag}: forced flex enabled at base, not at head ({h.get('failed')})")
                r = h.get("rel_vs_eager_logits")
                if h.get("enabled") and h.get("ok") and (r is None or r > 1e-3 or not h.get("grads_finite")):
                    bad.append(f"inkling {tag}: forced flex leaves eager: rel {r} grads finite {h.get('grads_finite')}")
    return bad


def head_is_worse(base, head):
    p = problems(base, head)
    return (bool(p), "; ".join(p) if p else "losses / tokens / weights match, step time within spread, peak not higher, tests no worse")


def _fmt(xs, f = "{:.4f}"):
    return "[" + ", ".join(f.format(x) for x in xs) + "]"


def table(obs):
    lines = ["| state | cell | stage | losses s1/s3/sN | step s med | peak alloc MiB | sha | engage | error |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for k, c in _cells(obs.get(name)).items():
            ls = _losses(c)
            keys = sorted(ls)
            lv = "/".join(f"{ls[s]:.5f}" for s in (keys[:1] + keys[2:3] + keys[-1:])) if keys else "-"
            sha = c.get("lora_sha") or c.get("tokens_sha") or {t: (c.get(f"tokens_{t}") or {}).get("graph_sha", "")[:12]
                                                                 for t in ("default", "forced") if c.get(f"tokens_{t}")} or ""
            eng = c.get("engage") or c.get("engage_partial") or ""
            lines.append(f"| {name} | {k} | {c.get('stage')} | {lv} | {c.get('step_s_med')} | {c.get('peak_alloc_mib')} | "
                         f"{str(sha)[:40]} | {str(eng)[:300]} | {' '.join(str(c.get('error') or '').split())[:200]} |")
    b, h = obs.get("base") or {}, obs.get("head") or {}
    bt, bsp, bm = _time(b)
    ht, hsp, hm = _time(h)
    lines += ["", f"- step time median of repeat medians: base {bt} {_fmt(bm)} | head {ht} {_fmt(hm)}",
              f"- peak alloc (max over repeats): base {_peak(b)} | head {_peak(h)}",
              f"- loss spread within state: base {_loss_spread(b):.2e} head {_loss_spread(h):.2e}"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        r0 = _cells(o).get("r0") or {}
        if r0.get("inkling"):
            for tag, r in r0["inkling"].items():
                lines.append(f"- {name} inkling {tag}: enabled={r.get('enabled')} impl={r.get('attn_impl')} ok={r.get('ok')} stats={r.get('stats')} "
                             f"logits {str(r.get('logits_sha'))[:12]} rel_vs_eager={r.get('rel_vs_eager_logits')} grad max/med="
                             f"{r.get('rel_vs_eager_grad_max')}/{r.get('rel_vs_eager_grad_med')} failed={r.get('failed')} {str(r.get('error') or '')[:160]}")
        for t in ("default", "forced"):
            if r0.get(f"tokens_{t}"):
                x = r0[f"tokens_{t}"]
                lines.append(f"- {name} decode {t}: eager {x.get('eager_sha', '')[:12]} graph {x.get('graph_sha', '')[:12]} equal={x.get('equal')} stats={x.get('stats')}")
        for k, c in (o.get("opt") or {}).items():
            lines.append(f"- {name} opt {k}: ok={c.get('ok')} sha={str(c.get('sha'))[:12]} {str(c.get('error') or '')[:120]}")
        t = o.get("test") or {}
        cs = t.get("cases") or {}
        counts = {}
        for c in cs.values():
            counts[c["outcome"]] = counts.get(c["outcome"], 0) + 1
        fails = [f"{x.split('::')[-1]}" for x, c in cs.items() if c["outcome"] in ("failed", "error")]
        lines.append(f"- {name} tests `{t.get('file')}` rc={t.get('rc')} carried={t.get('carried_from_head')} {counts} failing: {fails[:12]}")
        lines.append(f"- {name} versions: {r0.get('versions')}")
    if b and h:
        p = problems(b, h)
        lines += ["", "Head problems: " + ("; ".join(p) if p else "none")]
    return "\n".join(lines)
