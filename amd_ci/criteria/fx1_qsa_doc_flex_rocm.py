#!/usr/bin/env python3
"""Criteria: unsloth-zoo Qwen4 top-k QSA packed rows attend through a document flex BlockMask, gfx1151 ROCm,
base (5f82bb4f6) vs head (+ patch). Pairs with probes/fx1_qsa_doc_flex_probe.py.

Differential. The head's tests/test_qwen4_qsa_doc_flex.py runs in both states (copied into the base).
  base shows the defect: the GPU parity tests fail (the base has no QWEN4_QSA_DOC_FLEX_STATS / doc flex path).
  head is fixed: every test in the file passes, both GPU parity tests (fp32 force, bf16 default) RAN and passed,
  flex engaged (stats delta flex >= 4 per GPU test: 2 layers x 2 flex arms), fallback delta 0, no _FAILED latch.
Gates: HIP + gfx1151 + transformers 5.26 venv; each state imported its own checkout; pytest collected the file.
"""

from __future__ import annotations

TITLE = "unsloth-zoo Qwen4 top-k QSA document flex (packed rows) on gfx1151 ROCm, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "exclusive_gpu"]

GPU = "test_gpu_packed_flex_matches_stock_forward_and_backward"


def _p(o):
    return (o or {}).get("pytest") or {}


def _vt(s):
    try:
        return tuple(int(x) for x in str(s).split("+")[0].split(".")[:3])
    except ValueError:
        return (0, 0, 0)


def _gpu_ids(p):
    ids = list(p.get("passed") or []) + list(p.get("failed") or []) + list((p.get("skipped") or {}).keys())
    return sorted(i for i in ids if GPU in i)


def _per(p, tid):
    for k, v in (p.get("per_test") or {}).items():
        if k.split("::")[-1] == tid.split("::")[-1]:
            return v
    return {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        v = o.get("venv") or {}
        env = v.get("env") or {}
        out.append((f"{name} venv on HIP gfx1151, transformers 5.26",
                    not v.get("error") and bool(env.get("hip")) and str(env.get("arch") or "").startswith("gfx1151")
                    and env.get("cuda_available") is True and _vt(env.get("transformers"))[:2] == (5, 26),
                    f"{v.get('error') or ''} {env} steps {v.get('steps')} {str(v.get('log_tail') or '')[-400:]}"))
        ck = str(o.get("checkout") or "<none>")
        f = str(o.get("unsloth_zoo_file") or "")
        out.append((f"{name} imported its own unsloth_zoo", bool(f) and f.startswith(ck),
                    f"{f or o.get('unsloth_zoo_import_error')} (checkout {ck})"))
        p = _p(o)
        n = (p.get("n_passed") or 0) + (p.get("n_failed") or 0) + (p.get("n_skipped") or 0)
        out.append((f"{name} pytest ran and collected the test file", p.get("rc") in (0, 1) and n > 0,
                    f"rc={p.get('rc')} passed {p.get('n_passed')} failed {p.get('n_failed')} skipped {p.get('n_skipped')} "
                    f"{str(p.get('stderr_tail') or '')[-300:] if p.get('rc') not in (0, 1) else ''}"))
    b, h = obs.get("base") or {}, obs.get("head") or {}
    out.append(("head has the doc flex path, base does not (test borrowed at base)",
                h.get("has_doc_flex_stats") is True and b.get("has_doc_flex_stats") is False and b.get("test_borrowed") is True
                and h.get("test_borrowed") is False,
                f"head {h.get('has_doc_flex_stats')} base {b.get('has_doc_flex_stats')} borrowed base {b.get('test_borrowed')} head {h.get('test_borrowed')}"))
    hp = _p(h)
    gi = _gpu_ids(hp)
    out.append(("head GPU parity tests ran, not skipped (fp32 + bf16)",
                len(gi) == 2 and not any(i in (hp.get("skipped") or {}) for i in gi),
                f"{gi}; skipped {[(i, (hp.get('skipped') or {}).get(i)) for i in gi if i in (hp.get('skipped') or {})]}"))
    return out


def table(obs):
    rows = ["| state | test | result | flex / masks / over_budget / fallback delta | _FAILED latch | max abs diff | cosine |",
            "|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        p = _p(obs.get(st))
        res = {t: "pass" for t in p.get("passed") or []}
        res.update({t: "FAIL" for t in p.get("failed") or []})
        res.update({t: "skip: " + str(m)[:80] for t, m in (p.get("skipped") or {}).items()})
        for t in sorted(res):
            r = _per(p, t)
            d = r.get("stats_delta") or {}
            rows.append(f"| {st} | {t.split('::')[-1]} | {res[t]} | {d.get('flex')} / {d.get('masks')} / {d.get('over_budget')} / "
                        f"{d.get('fallback')} | {r.get('failed_latch') or '{}'} | "
                        f"{[f'{x:.3g}' for x in r.get('assert_close_max_abs') or []]} | {[f'{x:.6f}' for x in r.get('cosine') or []]} |")
    env = ((obs.get("head") or {}).get("venv") or {}).get("env") or {}
    rows.append("")
    rows.append(f"head venv: {env}")
    return "\n".join(rows)


def base_shows_defect(base):
    p = _p(base)
    bad = [t for t in (p.get("failed") or []) if GPU in t]
    msgs = {t: str((p.get("fail_msgs") or {}).get(t, ""))[:200] for t in bad}
    return len(bad) == 2, f"base GPU parity tests failing {len(bad)}/2: {msgs}"


def head_is_fixed(head):
    p = _p(head)
    problems, notes = [], []
    if p.get("failed"):
        problems.append(f"failing: {p['failed']} {[str(m)[:300] for m in (p.get('fail_msgs') or {}).values()]}")
    if p.get("skipped"):
        notes.append(f"skipped: {p['skipped']}")
    gi = _gpu_ids(p)
    for t in gi:
        r = _per(p, t)
        d = r.get("stats_delta") or {}
        ok = t in (p.get("passed") or []) and (d.get("flex") or 0) >= 4 and d.get("fallback", 1) == 0 and not r.get("failed_latch")
        line = (f"{t.split('::')[-1]}: {'pass' if t in (p.get('passed') or []) else 'not passed'}, flex calls {d.get('flex')}, masks {d.get('masks')}, "
                f"fallback {d.get('fallback')}, latch {r.get('failed_latch') or '{}'}, max abs diff {r.get('assert_close_max_abs')}, cosine {r.get('cosine')}")
        (notes if ok else problems).append(line)
    if len(gi) != 2:
        problems.append(f"GPU tests seen {gi}")
    notes.append(f"head pytest {p.get('n_passed')}/{p.get('n_failed')}/{p.get('n_skipped')} (passed/failed/skipped)")
    return not problems, "; ".join(problems + notes)
