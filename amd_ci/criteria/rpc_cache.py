#!/usr/bin/env python3
"""Criteria for probes/rpc_probe.py (diagnostic): ROCm load-probe verdicts persisted across processes.
Gates prove each process loaded and rendered; the table carries load seconds, probe log lines, cache files, PNG
sha256. Judged facts are non-timing only: head p2 answers from the stored verdict / probe cache, head tests pass."""

from __future__ import annotations

TITLE = "gfx1151: Studio ROCm load probes persisted across processes (base vs head, p1 / p2)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows"]
TAGS = ("base_p1", "base_p2", "head_p1", "head_p2")


def _arms(head: dict) -> dict:
    return head.get("arms") or {}


def _lines(rec: dict) -> list:
    return list(dict.fromkeys((rec.get("stdout_probe_lines") or []) + (rec.get("log_lines") or [])))


def _fresh_compile(rec: dict) -> bool:
    return any("regional compile probe" in ln and "stored verdict" not in ln for ln in _lines(rec))


def _stored(rec: dict) -> bool:
    return any("stored verdict" in ln or "from the probe cache" in ln for ln in _lines(rec))


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    arms = _arms(head)
    bad = [t for t in TAGS if (arms.get(t) or {}).get("verdict") != "ok"]
    return [
        ("base pytest ran", bool((base.get("pytest") or {}).get("cases")), str((base.get("pytest") or {}).get("rc"))),
        ("head pytest ran", bool((head.get("pytest") or {}).get("cases")), str((head.get("pytest") or {}).get("rc"))),
        ("all four processes loaded and rendered", not bad, f"model {head.get('model')}, failed {bad}"),
    ]


def head_is_worse(base: dict, head: dict) -> tuple:
    hp = head.get("pytest") or {}
    failed = sorted(k for k, v in (hp.get("cases") or {}).items() if v == "failed")
    if failed:
        return True, f"head tests failed: {failed[:5]}"
    arms = _arms(head)
    h1, h2 = arms.get("head_p1") or {}, arms.get("head_p2") or {}
    if _fresh_compile(h1) and not _stored(h2):
        return True, "head p2 re-ran the regional compile probe"
    return False, "diagnostic: see the table"


def table(obs: dict) -> str:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    arms = _arms(head)
    L = [f"torch {head.get('torch')} hip {head.get('hip')} arch {head.get('arch')} platform {head.get('platform')} "
         f"model {head.get('model')}", ""]
    for name, st in (("base", base), ("head", head)):
        p = st.get("pytest") or {}
        L.append(f"- pytest {name}: rc {p.get('rc')} passed {p.get('passed')} failed {p.get('failed')} "
                 f"skipped {p.get('skipped')} (head file copied in: {p.get('copied_from_head')})")
    L += ["", "| proc | verdict | load s | render s | fresh compile probe | stored / cache lines | png sha256 | "
          "cache files after |", "|---|---|---|---|---|---|---|---|"]
    for t in TAGS:
        r = arms.get(t) or {}
        files = sorted(k for k in (r.get("cache_after") or {}) if not k.startswith("_"))
        L.append(f"| {t} | {r.get('verdict')} | {r.get('load_s')} | {r.get('render_s')} | {_fresh_compile(r)} | "
                 f"{_stored(r)} | {(r.get('png_sha256') or '')[:16]} | {files} |")
    L.append("")
    for p in ("p1", "p2"):
        b, h = arms.get(f"base_{p}") or {}, arms.get(f"head_{p}") or {}
        L.append(f"- {p}: png base==head {b.get('png_sha256') == h.get('png_sha256')}, "
                 f"pixels base==head {b.get('pixel_sha256') == h.get('pixel_sha256')}")
    for t in TAGS:
        L.append(f"- {t} compile probe calls: {(arms.get(t) or {}).get('compile_probe_calls')}")
    for t in TAGS:
        L.append(f"- {t} log lines:")
        L += [f"    {ln}" for ln in _lines(arms.get(t) or {})[:20]]
    cap = head.get("cap") or {}
    for k, v in cap.items():
        L.append(f"- cap {k}: ok {v.get('ok')} why {v.get('why')} s {v.get('seconds')} threads "
                 f"{v.get('probe_compile_threads')} (inductor {v.get('inductor_compile_threads')}, cpu limit "
                 f"{v.get('natural_cpu_limit')}, ram {v.get('natural_ram_mib')}) children {v.get('child_processes_after')} "
                 f"err {v.get('error')}")
    return "\n".join(L)
