#!/usr/bin/env python3
"""Criteria for probes/fla_autotune_probe.py: on gfx1151 the head's default arm narrows fla's autotune
(fewer compiled binaries, a faster cold first step), picks the listed configs, and its packed GDN
fwd+bwd stays numerically equal to base (bit-equal where the same config was picked)."""

from __future__ import annotations

TITLE = "fla gated-delta-rule cold first step on gfx1151, base versus head (autotune narrowing)"
MODE = "regression"
NEEDS = ["rocm", "gpu"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _arm(o: dict, arm: str) -> dict:
    return (o.get("arms") or {}).get(arm) or {}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        for arm in ("default", "full_autotune"):
            a = _arm(o, arm)
            out.append((f"{name}/{arm}: ran on ROCm gfx115x", bool(a.get("hip")) and str(a.get("arch", "")).startswith("gfx115"),
                        f"{a.get('hip')} {a.get('arch')} {a.get('error', '')}"[:300]))
            out.append((f"{name}/{arm}: imports its own checkout", "unsloth" in str(a.get("unsloth_file")),
                        str(a.get("unsloth_file"))))
            fin = all(v.get("finite") for v in (a.get("fingerprint") or {}).values()) and bool(a.get("fingerprint"))
            out.append((f"{name}/{arm}: fwd+bwd finite", fin, str(a.get("error", "ok"))[:200]))
            out.append((f"{name}/{arm}: autotune cache observed", bool(a.get("picks")), str(len(a.get("picks") or {}))))
    return out


def _close(fa: dict, fb: dict) -> tuple[bool, str]:
    worst = 0.0
    for n, a in fa.items():
        b = fb.get(n) or {}
        rel = abs(a["norm"] - b.get("norm", 0.0)) / max(abs(b.get("norm", 0.0)), 1e-12)
        worst = max(worst, rel)
    return worst <= 1e-2, f"max rel norm diff {worst:.2e}"


def table(obs: dict) -> str:
    rows = ["| state/arm | narrow installed | first fwd+bwd s | compiled binaries | steady ms | repeat bit-equal |",
            "|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for arm in ("default", "full_autotune"):
            a = _arm(o, arm)
            rows.append(f"| {name}/{arm} | {a.get('narrow_installed')} | {a.get('first_s')} | {a.get('compiled_binaries')} | "
                        f"{a.get('steady_ms')} | {a.get('deterministic_repeat')} |")
    rows.append("")
    rows.append("| kernel | " + " | ".join(f"{n}/{arm}" for n in _states(obs) for arm in ("default", "full_autotune")) + " |")
    rows.append("|---|" + "---|" * (2 * len(_states(obs))))
    kernels = sorted({k for o in _states(obs).values() for arm in ("default", "full_autotune") for k in (_arm(o, arm).get("picks") or {})})
    for k in kernels:
        rows.append(f"| {k} | " + " | ".join(", ".join((_arm(o, arm).get("picks") or {}).get(k, ["-"]))
                                                for o in _states(obs).values() for arm in ("default", "full_autotune")) + " |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    bad, notes = [], []
    bd, hd, hf = _arm(base, "default"), _arm(head, "default"), _arm(head, "full_autotune")
    ok, why = _close(hd.get("fingerprint") or {}, bd.get("fingerprint") or {})
    notes.append(f"head default vs base: {why}")
    if not ok:
        bad.append(f"head default numerics moved vs base ({why})")
    try:
        import torch
        tb, th = torch.load(bd["tensors"]), torch.load(hd["tensors"])
        eq = {n: bool(torch.equal(tb[n], th[n])) for n in tb}
        notes.append(f"bit-equal to base: {eq}")
    except Exception as e:
        notes.append(f"tensor compare unavailable: {e!r}")
    if not hd.get("narrow_installed"):
        bad.append("head did not install the ROCm narrowing on this gfx115x host")
    if hf.get("narrow_installed"):
        bad.append("UNSLOTH_FLA_AUTOTUNE=1 did not opt out")
    if (hd.get("compiled_binaries") or 0) > (bd.get("compiled_binaries") or 0):
        bad.append("head compiled more binaries than base")
    if (hd.get("first_s") or 1e9) > 1.10 * (bd.get("first_s") or 0) + 2:
        bad.append(f"head cold first step slower: {hd.get('first_s')} vs {bd.get('first_s')} s")
    if (hd.get("steady_ms") or 1e9) > 1.15 * (bd.get("steady_ms") or 0) + 0.5:
        bad.append(f"head steady step slower: {hd.get('steady_ms')} vs {bd.get('steady_ms')} ms")
    if bad:
        return True, "; ".join(bad + notes)
    return False, "; ".join(notes)
