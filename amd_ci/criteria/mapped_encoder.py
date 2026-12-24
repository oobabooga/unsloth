#!/usr/bin/env python3
"""Criteria for probes/mapped_encoder_probe.py: the base copies the file's weights, the head leaves them mapped and
keeps the commit memory of the copy free; both read the same weights; the head's own tests pass."""

TITLE = "Windows: a text encoder that free RAM holds stays on its mapped file"
MODE = "differential"
NEEDS = ["windows", "nvidia", "discrete_gpu"]


def _arm(o, name):
    return ((o or {}).get("arms") or {}).get(name) or {}


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        bad = {k: v["error"][:300] for k, v in (o.get("arms") or {}).items() if "error" in v}
        out.append((f"{s}: all arms ran", len(o.get("arms") or {}) == 10 and not bad, str(o.get("error") or bad)))
    return out


def base_shows_defect(o):
    m = [_arm(o, f"warm{i}").get("copied_mib", 0) for i in (1, 2)]
    return min(m) > 1000, f"copied {m} MiB"


def head_is_fixed(o):
    m = [_arm(o, f"warm{i}").get("copied_mib", -1) for i in (1, 2)]
    t = (o.get("tests") or {}).get("rc")
    return m == [0, 0] and t == 0, f"copied {m} MiB, tests rc {t}"


def table(obs):
    rows = ["| state | arm | copied MiB | read ahead s | keep s | pass 1 s | pass 2 s | pass 3 s | all s | lowest free commit MiB | freed after unload s |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        o = obs.get(s) or {}
        for k, a in (o.get("arms") or {}).items():
            rows.append(f"| {s} | {k} | " + " | ".join(str(a.get(x, "")) for x in (
                "copied_mib", "read_ahead_s", "keep_s", "pass1_s", "pass2_s", "pass3_s", "total_s", "commit_low", "released_after_s")) + " |")
        rows.append(f"| {s} | file {o.get('gib')} GiB: cold read {o.get('file_cold_s')} s, warm {o.get('file_warm_s')} s | | | | | | | | | |")
    return "\n".join(rows)
