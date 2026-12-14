#!/usr/bin/env python3
"""Criteria: does the Studio NPU path (pinned FastFlowLM install, validate, catalog, chat) work at the
head as it did at the base, on a real XDNA 2 NPU?

Pairs with probes/npu_flm_probe.py. Gates (INCONCLUSIVE when they fail): both states saw a supported
XDNA 2 NPU, and the base passes the whole direct flow (else the host, not the PR, is broken).
Head problems: any failed step, an installed FastFlowLM that is not the head's pin, a hidden-label or
GPU model leaking into the catalog, a capped tag above its cap, an empty or non-200 chat, a failed
in-place upgrade from the base pin, or a failed Lemonade-mode flow.
"""

from __future__ import annotations

TITLE = "Studio NPU: pinned FastFlowLM installs, validates and chats on XDNA 2, base versus head"
MODE = "regression"
NEEDS: list[str] = []

CAPS = {"lfm3:1.7b": 32768, "lfm3-dspark:1.7b": 32768, "qwen3.8-mtp:27b": 8192, "qwen3.8-dflash2:27b": 8192}


def _bare(v) -> str:
    return str(v or "").lstrip("v")


def env_problems(o: dict) -> list[str]:
    if not o:
        return ["no observation"]
    if o.get("_missing_output") or o.get("_parse_error"):
        return [f"probe wrote no usable JSON (rc {o.get('_probe_rc')})"]
    if o.get("probe_error"):
        return [f"probe crashed: {o['probe_error']}"]
    d = o.get("detect") or {}
    if not d.get("supported"):
        return [f"no supported XDNA 2 NPU: {d} host {o.get('host')}"]
    return []


def flow_problems(f: dict, pin: str, label: str, *, chat: bool = True) -> list[str]:
    if not f:
        return [f"{label}: not run"]
    e = f.get("enable") or {}
    if not e.get("ok"):
        return [f"{label}: enable failed: {e.get('error')}"]
    out = []
    if _bare(f.get("flm_version")) != _bare(pin):
        out.append(f"{label}: FastFlowLM {f.get('flm_version')} installed, pin is {pin}")
    c = f.get("catalog") or {}
    if c.get("error") or not c.get("count"):
        out.append(f"{label}: catalog {c.get('error') or 'empty'}")
    for k in ("hidden_label_leaks", "gpu_leaks"):
        if c.get(k):
            out.append(f"{label}: {k} {c[k]}")
    for tag, cap in CAPS.items():
        got = (c.get("context") or {}).get(tag)
        if got is not None and got > cap:
            out.append(f"{label}: {tag} offers {got} context, engine cap {cap}")
    if not chat:
        return out
    for step in ("download", "load", "unload"):
        if not (f.get(step) or {}).get("ok"):
            out.append(f"{label}: {step} failed: {(f.get(step) or {}).get('error')}")
    for step in ("chat", "tool_history"):
        r = f.get(step) or {}
        if r.get("status") != 200:
            out.append(f"{label}: {step} HTTP {r.get('status')}: {r.get('error')}")
        elif not (r.get("content") or "").strip():
            out.append(f"{label}: {step} empty answer")
    if f.get("load", {}).get("ok") and "5" not in ((f.get("chat") or {}).get("content") or ""):
        out.append(f"{label}: 2+3 answered {(f.get('chat') or {}).get('content')!r}")
    return out


def problems(o: dict, *, extras: bool) -> list[str]:
    env = env_problems(o)
    if env:
        return env
    pin = o.get("pinned_flm")
    out = flow_problems(o.get("direct") or {}, pin, "direct")
    if extras:
        up = o.get("upgrade") or {}
        if not up.get("skipped"):
            out += flow_problems(up, pin, "upgrade", chat = False)
            if up.get("enable", {}).get("ok") and not up.get("model_folder_kept"):
                out.append("upgrade: the downloaded model folder was lost")
        out += flow_problems(o.get("lemonade") or {}, pin, "lemonade")
    return out


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        env = env_problems(obs.get(name) or {})
        out.append((f"{name}: supported XDNA 2 NPU", not env, "; ".join(env) or str((obs.get(name) or {}).get("detect"))))
    base = obs.get("base") or {}
    if not env_problems(base):
        bp = problems(base, extras = False)
        out.append(("base passes the direct NPU flow (else the host is broken)", not bp, "; ".join(bp) or "ok"))
    return out


def table(obs: dict) -> str:
    rows = ["| state | pin | installed | enable s | catalog | chat | tool history | upgrade | lemonade | problems |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name)
        if not o:
            continue
        d = o.get("direct") or {}
        up, lm = o.get("upgrade") or {}, o.get("lemonade") or {}
        rows.append(
            f"| {name} | {o.get('pinned_flm')} | {d.get('flm_version')} | {(d.get('enable') or {}).get('s')} | "
            f"{(d.get('catalog') or {}).get('count')} | {(d.get('chat') or {}).get('content', '-')!r} | "
            f"{(d.get('tool_history') or {}).get('status')} | "
            f"{up.get('skipped') or up.get('flm_version') or '-'} | {lm.get('flm_version') or '-'} "
            f"{(lm.get('chat') or {}).get('status', '')} | "
            f"{'; '.join(problems(o, extras = name == 'head')) or 'none'} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    hp = problems(head, extras = True)
    if hp:
        return True, "head: " + "; ".join(hp)
    return False, "pinned FastFlowLM installs, validates, lists and chats at base and head; head upgrades in place and runs under Lemonade"


def state_is_fixed(name: str, o: dict):
    p = problems(o, extras = name == "head")
    return (not p, "; ".join(p))
