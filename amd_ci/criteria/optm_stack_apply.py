#!/usr/bin/env python3
"""Criteria: Muon eager stack apply (UNSLOTH_MUON_STACK_APPLY) on gfx1151, base vs head (+ the head's kill switch).

Regression mode. Head is WORSE when:
  * a Muon unit test fails / errors at the head while the same test id passed at the base, or any
    tests/test_muon_stack_apply.py test fails (head-only file)
  * microbench weights after 10 fixed steps are not bit-identical: base a1 / a2 / head on / head off must share
    one sha256 per config (on = new path, off = the previous per-weight path)
  * head on is slower than head off in the interleaved microbench beyond noise: median(on) > median(off) + tol,
    tol = max(3 x the base A/A gap |a1 - a2|, 3 x the largest round-to-round spread of either head arm)
  * a head SFT cell did not finish while the base did, has non-finite LoRA weights, or its per-step losses differ
    from base run1 by more than max(3 x the base run-to-run per-step spread, 1e-6 x |loss|)
  * engagement: head on never cast (microbench calls["on"]["cast"] == 0) or head off cast at all
Gates: the GPU is gfx1151 under ROCm; each state's bench loaded its own checkout's muon.py and its SFT imported its
own checkout's unsloth; the switch is in the head's muon.py and not in the base's; base run1 SFT finished.
"""
from __future__ import annotations

import statistics

TITLE = "Muon eager stack apply (one cast + one foreach add per LoRA stack) on gfx1151: base vs head vs head switch off"
MODE = "regression"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]
CONFIGS = ("0.6B", "1.7B")
HEAD_ON = ("on1", "on2", "on3")
HEAD_OFF = ("off1", "off2", "off3")


def _bench(o):
    return (o or {}).get("bench") or {}


def _sft(o, k):
    return (((o or {}).get("sft") or {}).get(k)) or {}


def _cases(o):
    return ((o or {}).get("test") or {}).get("cases") or {}


def _ok(c):
    return c.get("stage") == "done" and c.get("finite_lora") is True and bool(c.get("losses"))


def _under(f, ck):
    f, ck = str(f or "").replace("\\", "/"), str(ck or "").replace("\\", "/")
    return bool(f) and bool(ck) and f.startswith(ck)


def _spread(base):
    runs = [_sft(base, k).get("losses") or [] for k in ("run1", "run2", "run3")]
    runs = [r for r in runs if r]
    if len(runs) < 2:
        return None
    return max(abs(x - y) for r in runs[1:] for x, y in zip(runs[0], r))


def _timing(base, head, cfg):
    hb, bb = _bench(head).get("configs", {}).get(cfg) or {}, _bench(base).get("configs", {}).get(cfg) or {}
    hm, bm = hb.get("median_ms") or {}, bb.get("median_ms") or {}
    hr = hb.get("rounds_ms") or {}
    if "on" not in hm or "off" not in hm:
        return None
    aa = abs(bm["a1"] - bm["a2"]) if "a1" in bm and "a2" in bm else 0.0
    rr = max((max(v) - min(v)) for v in hr.values()) if hr else 0.0
    return {"on": hm["on"], "off": hm["off"], "base_a1": bm.get("a1"), "base_a2": bm.get("a2"),
            "aa_gap": aa, "round_spread": rr, "tol": max(3 * aa, 3 * rr),
            "speedup_off_over_on": hm["off"] / hm["on"] if hm["on"] else None}


def gates(obs):
    out = []
    b, h = obs.get("base") or {}, obs.get("head") or {}
    for name, o in (("base", b), ("head", h)):
        bn = _bench(o)
        v = bn.get("versions") or {}
        out.append((f"{name} bench ran on gfx1151 ROCm with its own checkout's muon.py",
                    bn.get("stage") == "done" and bool(v.get("hip")) and "gfx1151" in str(v.get("arch"))
                    and _under(bn.get("muon_file"), o.get("checkout")),
                    f"stage={bn.get('stage')} arch={v.get('arch')} hip={v.get('hip')} file={bn.get('muon_file')} "
                    f"err={str(bn.get('error') or '')[:300]}"))
    for name, o, k in (("base", b, "run1"), ("head", h, "on1")):
        c = _sft(o, k)
        out.append((f"{name} {k} SFT imported its own checkout's unsloth and finished",
                    _ok(c) and _under(c.get("unsloth_file"), o.get("checkout")),
                    f"stage={c.get('stage')} file={c.get('unsloth_file')} err={str(c.get('error') or '')[:300]}"))
    out.append(("the switch is in the head's muon.py and not the base's",
                h.get("stack_apply_in_source") is True and b.get("stack_apply_in_source") is False,
                f"head={h.get('stack_apply_in_source')} base={b.get('stack_apply_in_source')}"))
    return out


def head_is_worse(base, head):
    bad, notes = [], []
    bcases = _cases(base)
    for tid, c in _cases(head).items():
        if c.get("outcome") in ("failed", "error"):
            new_file = "test_muon_stack_apply" in tid
            if new_file or (bcases.get(tid) or {}).get("outcome") == "passed":
                bad.append(f"head test `{tid}` {c.get('outcome')}: {' '.join(c.get('message', '').split())[:200]}")
            else:
                notes.append(f"`{tid}` {c.get('outcome')} at head and not passing at base (preexisting)")
    for cfg in CONFIGS:
        hb = _bench(head).get("configs", {}).get(cfg) or {}
        bb = _bench(base).get("configs", {}).get(cfg) or {}
        hashes = {**{f"base {k}": v for k, v in (bb.get("sha256") or {}).items()},
                  **{f"head {k}": v for k, v in (hb.get("sha256") or {}).items()}}
        if len(hashes) < 4 or len(set(hashes.values())) != 1:
            bad.append(f"{cfg}: weights after 10 steps not bit-identical across arms: "
                       + ", ".join(f"{k}={str(v)[:12]}" for k, v in hashes.items()))
        calls = hb.get("calls") or {}
        on, off = (calls.get("on") or {}).get("cast", 0), (calls.get("off") or {}).get("cast", 0)
        if not on:
            bad.append(f"{cfg}: head on never took the cast path (calls {calls.get('on')})")
        if off:
            bad.append(f"{cfg}: head off cast {off} times (kill switch ignored)")
        t = _timing(base, head, cfg)
        if t is None:
            bad.append(f"{cfg}: no head on/off timing")
        else:
            notes.append(f"{cfg}: on {t['on']:.2f} ms, off {t['off']:.2f} ms (x{t['speedup_off_over_on']:.2f}), "
                         f"base A/A {t['base_a1']} / {t['base_a2']}, tol {t['tol']:.2f}")
            if t["on"] > t["off"] + t["tol"]:
                bad.append(f"{cfg}: head on {t['on']:.2f} ms slower than off {t['off']:.2f} ms beyond tol {t['tol']:.2f}")
    ref = _sft(base, "run1")
    sp = _spread(base) or 0.0
    for k in HEAD_ON + HEAD_OFF:
        hc = _sft(head, k)
        if not _ok(hc):
            if _ok(ref):
                bad.append(f"head {k}: base finished, head {hc.get('stage')} {str(hc.get('error') or '')[:300]}")
            continue
        if _ok(ref):
            rl, hl = ref["losses"], hc["losses"]
            if len(rl) != len(hl):
                bad.append(f"head {k}: {len(hl)} logged steps vs base {len(rl)}")
            for s, (x, y) in enumerate(zip(rl, hl)):
                tol = max(3 * sp, 1e-6 * abs(x))
                if abs(x - y) > tol:
                    bad.append(f"head {k} step {s + 1}: loss {y!r} vs base {x!r} (tol {tol:.3g})")
                    break
    on = [_sft(head, k).get("opt_ms") for k in HEAD_ON if _ok(_sft(head, k))]
    off = [_sft(head, k).get("opt_ms") for k in HEAD_OFF if _ok(_sft(head, k))]
    son = [_sft(head, k).get("step_ms") for k in HEAD_ON if _ok(_sft(head, k))]
    soff = [_sft(head, k).get("step_ms") for k in HEAD_OFF if _ok(_sft(head, k))]
    if on and off:
        notes.append(f"SFT optimizer step median on {statistics.median(on):.2f} ms vs off {statistics.median(off):.2f} ms; "
                     f"whole step on {statistics.median(son):.1f} ms vs off {statistics.median(soff):.1f} ms")
    notes.append(f"base SFT run-to-run max per-step loss spread {sp:.3g}")
    if bad:
        return True, "; ".join(bad + notes)
    return False, "bitwise equal weights, losses within base spread, kill switch honoured; " + "; ".join(notes)


def table(obs):
    rows = ["| state | config | arm | median ms | rounds ms | sha256 | calls |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        bn = _bench(obs.get(name))
        for cfg, c in (bn.get("configs") or {}).items():
            for arm, m in (c.get("median_ms") or {}).items():
                rows.append(f"| {name} | {cfg} | {arm} | {m:.2f} | {[round(x, 2) for x in c['rounds_ms'][arm]]} | "
                            f"{str((c.get('sha256') or {}).get(arm))[:12]} | {(c.get('calls') or {}).get(arm)} |")
    rows += ["", "| state | SFT cell | switch | opt ms | step ms | final loss | dtypes |", "|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        for k, c in ((obs.get(name) or {}).get("sft") or {}).items():
            if _ok(c):
                rows.append(f"| {name} | {k} | {c.get('switch')} | {c.get('opt_ms'):.2f} | {c.get('step_ms'):.1f} | "
                            f"{c['losses'][-1]!r} | {c.get('lora_dtypes')} |")
            else:
                rows.append(f"| {name} | {k} | {c.get('switch')} | {c.get('stage')} | | "
                            f"{' '.join(str(c.get('error') or '').split())[:200].replace('|', '/')} | |")
    for name in ("base", "head"):
        o = obs.get(name) or {}
        t = o.get("test") or {}
        rows.append(f"\n- {name} pytest rc {t.get('rc')} files {t.get('files')}: "
                    + ", ".join(f"{sum(1 for c in _cases(o).values() if c.get('outcome') == s)} {s}"
                                for s in ("passed", "failed", "error", "skipped")))
        rows.append(f"- {name} pip: {o.get('pip')}")
    return "\n".join(rows)
