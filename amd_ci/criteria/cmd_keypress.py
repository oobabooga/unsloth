#!/usr/bin/env python3
"""Criteria: base lets a hanging cmd line run; head refuses every line real cmd hangs on and,
outside the PR's declared conservative set, refuses no line that finishes. Pairs with
probes/cmd_keypress_probe.py."""

from __future__ import annotations

TITLE = "cmd lines that wait for a key, real Windows host cmd vs the checkout's check"
MODE = "differential"
NEEDS: list[str] = ["windows"]


def _split(o: dict):
    res = o.get("results") or []
    look = set(o.get("needs_a_look") or [])
    missed = [r["command"] for r in res if r["hung"] and not r.get("refused_host")]
    extra = [r["command"] for r in res if not r["hung"] and r.get("refused_host") and r["command"] not in look]
    look_extra = [r["command"] for r in res if not r["hung"] and r.get("refused_host") and r["command"] in look]
    return res, missed, extra, look_extra


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        res = o.get("results") or []
        out.append((f"{name} ran commands on Windows", bool(res) and o.get("platform") == "win32",
                    f"{len(res)} commands, platform {o.get('platform')}, {o.get('error', '')}"))
    head = obs.get("head") or {}
    out.append(("head classifier loaded", bool(head.get("has_classifier")) and not head.get("classifier_error"),
                str(head.get("classifier_error", "ok"))))
    return out


def table(obs: dict) -> str:
    rows = ["| state | commands | hung on real cmd | refused | missed hangs | refused but finished (undeclared) | refused but finished (declared conservative) |",
            "|---|---|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if not o:
            continue
        res, missed, extra, look_extra = _split(o)
        rows.append(f"| {name} | {len(res)} | {sum(r['hung'] for r in res)} | "
                    f"{sum(bool(r.get('refused_host')) for r in res)} | "
                    f"{'; '.join(f'`{m}`' for m in missed) or 'none'} | "
                    f"{'; '.join(f'`{m}`' for m in extra) or 'none'} | {len(look_extra)} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> tuple[bool, str]:
    res = base.get("results") or []
    hung = [r["command"] for r in res if r["hung"]]
    issue = r"more urensoftware\index.html urensoftware\reports.html"
    ok = issue in hung and not base.get("has_classifier")
    return ok, f"{len(hung)} lines hang on real cmd; issue line hangs: {issue in hung}"


def head_is_fixed(head: dict) -> tuple[bool, str]:
    _res, missed, extra, look_extra = _split(head)
    ok = not missed and not extra
    return ok, (f"missed {len(missed)}: {missed[:20]}; undeclared false refusals {len(extra)}: {extra[:20]}; "
                f"declared conservative refusals {len(look_extra)}")
