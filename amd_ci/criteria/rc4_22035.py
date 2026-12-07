#!/usr/bin/env python3
"""RC4 #22035 post-merge diagnostic: QLoRA loss A/B, decode logits vs dequantize, decode speed on gfx1151."""
from __future__ import annotations

TITLE = "RC4 unsloth#22035 post-merge: QLoRA loss, decode KL vs dequantize, decode speed (gfx1151)"
DIAGNOSTIC = True
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def _runs(obs):
    return (obs or {}).get("runs") or {}


def gates(obs):
    h = obs.get("head") or {}
    runs = _runs(h)
    out = [("head built venv + zoo", bool(h.get("zoo_git_head")) and not h.get("error"), str(h.get("error") or (h.get("build") or {}).get("error"))[:300]),
           ("at least one bnb variant measured", any((r.get("cell") or {}).get("kl") or (r.get("cell") or {}).get("train") for r in runs.values()),
            str({k: (r.get("cell") or {}).get("stage") for k, r in runs.items()}))]
    for k, r in runs.items():
        v = (r.get("cell") or {}).get("versions") or {}
        out.append((f"{k}: imported this state's checkouts", "_w" in str(v.get("zoo_file")) and "site-packages" not in str(v.get("unsloth_file")),
                    f"{v.get('unsloth_file')} | {v.get('zoo_file')}"))
    return out


def _table(st, obs):
    rows = [f"# {st}: unsloth {obs.get('unsloth_git_head')} zoo {obs.get('zoo_git_head')}"]
    for k, r in _runs(obs).items():
        c = r.get("cell") or {}
        rows.append(f"## {k}: install rc {r.get('install_rc')} stage {c.get('stage')} versions {c.get('versions')} rule {c.get('device_rule')} err {str(c.get('error'))[:400]}")
        if c.get("train"):
            rows.append(f"- train: {c['train']}")
        for g in c.get("kl") or []:
            rows.append(f"- kl: {g}")
        for g in c.get("speed") or []:
            rows.append(f"- speed: {g}")
        if c.get("traceback"):
            rows.append("```\n" + str(c["traceback"])[-1500:] + "\n```")
        if not c:
            rows.append("```\n" + str(r.get("log_tail") or r.get("install_tail"))[-2000:] + "\n```")
    return rows


def table(obs):
    rows = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        if o and not o.get("_skipped"):
            rows += _table(st, o)
    return "\n".join(rows)


def head_is_worse(base, head):
    return False, "diagnostic only, judged by hand"
