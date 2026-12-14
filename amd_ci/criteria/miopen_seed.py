#!/usr/bin/env python3
"""Criteria for probes/miopen_seed_probe.py (unslothai/unsloth#23480).

Defect (base): when H3-Image's hook or the startup warm runs before the first conv, MIOPEN_USER_DB_PATH is
unset at that conv, so MIOpen never opens the shipped db in the process. Fixed (head): it is set to the
seeded db at the first conv in both orders, and MIOpen's log names that db during the first conv.

Gates keep it non-vacuous: the stack must match a shipped db (else every arm declines alike), the
pipe_first control must show the db in MIOpen's log on every tree (else the log cannot see it), and
every run must finish its conv."""

from __future__ import annotations

TITLE = "ROCm MIOpen user db set before the first conv (H3-Image hook, startup warm)"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _runs(state: dict, arm: str) -> list:
    return (state.get("arms") or {}).get(arm) or []


def _sees_db(run: dict) -> bool:
    return bool(run.get("env_at_first_conv")) and (run.get("first_conv_log_mentions_db") or 0) > 0


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, st in _states(obs).items():
        runs = [r for a in ("pipe_first", "h3_conv_first", "warm_release") for r in _runs(st, a)]
        errs = [f"{r.get('arm')}: {r.get('error')}" for r in runs if r.get("error") or r.get("rc") != 0]
        out.append((f"{name}: every arm ran its conv", bool(runs) and not errs, "; ".join(errs)[:300] or f"{len(runs)} runs"))
        elig = [tuple(r.get("eligible") or ()) for r in _runs(st, "pipe_first")]
        out.append((f"{name}: stack matches a shipped db", bool(elig) and all(e and e[0] for e in elig)
                    and all(r.get("shipped_db") for r in _runs(st, "pipe_first")),
                    str(elig[:1]) + " " + str((_runs(st, "pipe_first") or [{}])[0].get("stack"))))
        ctl = _runs(st, "pipe_first")
        out.append((f"{name}: control (db before first conv) shows the db in MIOpen's log",
                    bool(ctl) and all(_sees_db(r) for r in ctl),
                    str([r.get("first_conv_log_mentions_db") for r in ctl])))
    return out


def table(obs: dict) -> str:
    states = _states(obs)
    rows = ["| state | arm | env at first conv | MIOpen log lines naming db (first conv / all) | late install | conv mean |",
            "|---|---|---|---|---|---|"]
    for name, st in states.items():
        for arm in ("pipe_first", "h3_conv_first", "warm_release"):
            for r in _runs(st, arm):
                env = r.get("env_at_first_conv")
                rows.append(f"| {name} | {arm} | {'set' if env else 'unset'} | {r.get('first_conv_log_mentions_db')} / "
                            f"{r.get('log_mentions_db')} | {r.get('install_late', '-')} | {r.get('conv_mean')} |")
    return "\n".join(rows)


def _defect_arms(state: dict) -> list:
    return _runs(state, "h3_conv_first") + _runs(state, "warm_release")


def base_shows_defect(base: dict) -> bool:
    arms = _defect_arms(base)
    return bool(arms) and all(not r.get("env_at_first_conv") and not r.get("first_conv_log_mentions_db") for r in arms)


def head_is_fixed(head: dict) -> bool:
    arms = _defect_arms(head) + _runs(head, "pipe_first")
    return bool(_defect_arms(head)) and all(_sees_db(r) for r in arms)


def state_is_fixed(name: str, obs: dict) -> bool:
    return head_is_fixed(obs)
