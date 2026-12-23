#!/usr/bin/env python3
"""Verdicts of the INT8 checks do not change, and no child fails, base versus head."""
TITLE = "First-start INT8 kernel builds, base versus head"
MODE = "regression"
NEEDS = ["gpu", "nvidia", "multi_gpu"]
KEYS = ("cos", "rel_l1", "sharp_cos", "ok", "impl")
def _st(obs): return {k: v for k, v in obs.items() if not k.startswith("_")}
def _v(s):
    v = s.get("verdict") or {}; l = v.get("long") or {}
    return [v.get(k) for k in KEYS] + [{k: x for k, x in sorted(l.items())}, s.get("parity"), s.get("parity_ok")]
def gates(obs):
    out = []
    for n, o in _st(obs).items():
        s = o.get("steps") or []
        out.append((f"{n}: every child ran on ROCm Triton", bool(s) and all(x.get("hip") and x.get("impl") == "triton" for x in s), str([x.get("error", "")[-200:] for x in s if x.get("error")])))
    return out
def table(obs):
    cols = ("cpu_count", "started", "early_s", "early_compiles", "stop_wait_s", "check_s", "check_compiles", "check_main_thread_compiles", "prepare_s", "compile_cpu_s", "peak_rss_mib", "peak_gpu_mib", "wall_s")
    rows = ["| state | step | env | " + " | ".join(cols) + " | min_tokens |", "|" + "---|" * (len(cols) + 4)]
    for n, o in _st(obs).items():
        for s in o.get("steps") or []:
            rows.append(f"| {n} | {s.get('step')} | {s.get('env')} | " + " | ".join(str(s.get(c, '')) for c in cols) + f" | {(s.get('verdict') or {}).get('min_tokens')} |")
    return "\n".join(rows)
def head_is_worse(base, head):
    b, h = base.get("steps") or [], head.get("steps") or []
    bad = [f"{y.get('step')}: {y['error'][-200:]}" for x, y in zip(b, h) if y.get("error") and not x.get("error")]
    bad += [f"{y.get('step')} verdict {_v(x)} -> {_v(y)}" for x, y in zip(b, h) if not x.get("error") and not y.get("error") and _v(x) != _v(y)]
    return bool(bad), "; ".join(bad)[:1500] or "verdicts identical"
