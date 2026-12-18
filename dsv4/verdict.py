#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Verdict of the DeepSeek V4 KV-preemption GPU check from the result JSONs run_kit.sh writes into OUT.

PASS needs all of:
  on_pair   candidate + preemption (Studio argv with --preempt-ram): both requests HTTP 200 with n_predict tokens, at least
            one park, and each request's tokens equal to its solo run on the same server (on_solo_A / on_solo_B).
  off_pair  candidate with LLAMA_DSV4_PREEMPT_POOL=0 (the pooled DeepSeek cache without parking): shows the defect, one
            request fails with "Context size has been exceeded". If it does not, the setup does not reproduce the problem
            and the run is VOID, not a pass.
  decode    single user, candidate median decode tok/s inside the release arm's A/A spread (3 interleaved reps each).
Release pair / solo results are reported (what users get today), not gated.
If on_pair's text differs from solo, ctl_pair (both requests resident at a larger -c, no parks) says whether two
concurrent sequences already change the greedy text without any park (batch numerics), which is then not a park defect.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def first_diff(a, b):
    if a is None or b is None:
        return "missing"
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def parks(r) -> int:
    return int(((r or {}).get("preempt") or {}).get("parks", 0) or 0)


def main() -> int:
    out = Path(sys.argv[1])
    n_predict = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    ok, void, lines = True, False, []

    on = load(out / "on_pair.json")
    if on is None:
        print("VOID: on_pair.json missing")
        return 2
    total_parks = sum(parks(on[n]) for n in ("A", "B"))
    for n in ("A", "B"):
        r = on[n]
        solo = load(out / f"on_solo_{n}.json")
        d = first_diff(r.get("tokens"), (solo or {}).get("tokens"))
        good = r["status"] == 200 and len(r.get("tokens") or []) == n_predict and d is None
        ok &= good
        lines.append(f"on_pair {n}: HTTP {r['status']}, {len(r.get('tokens') or [])} tokens, parks {parks(r)}, "
                     f"vs solo: {'equal' if d is None else f'first differing token {d}'} -> {'ok' if good else 'FAIL'}")
    if total_parks < 1:
        ok = False
        lines.append("on_pair: no park at all -> FAIL (the pool never filled, or preemption is off; check /props.preempt)")

    off = load(out / "off_pair.json")
    if off is None:
        void = True
        lines.append("off_pair missing -> VOID (no base arm)")
    else:
        bad = [n for n in ("A", "B") if off[n]["status"] != 200]
        hit = any("Context size has been exceeded" in json.dumps(off[n].get("error")) for n in bad)
        lines.append(f"off_pair (LLAMA_DSV4_PREEMPT_POOL=0): failed {bad or 'none'}, "
                     f"'Context size has been exceeded' {'seen' if hit else 'NOT seen'}")
        if not hit:
            void = True
            lines.append("  -> VOID: the base arm does not show the defect at this -c; raise the prompt size or lower -c")

    ctl = load(out / "ctl_pair.json")
    if ctl is not None:
        for n in ("A", "B"):
            solo = load(out / f"on_solo_{n}.json")
            lines.append(f"ctl_pair {n} (both resident, parks {parks(ctl[n])}): vs solo "
                         f"{first_diff(ctl[n].get('tokens'), (solo or {}).get('tokens'))} (None = equal)")

    rel = load(out / "rel_pair.json")
    if rel is not None:
        for n in ("A", "B"):
            r = rel[n]
            solo = load(out / f"rel_solo_{n}.json")
            lines.append(f"release pair {n}: HTTP {r['status']}, {len(r.get('tokens') or [])} tokens, vs release solo "
                         f"{first_diff(r.get('tokens'), (solo or {}).get('tokens'))} (None = equal)")

    rel_d = [x["tps"] for i in (1, 2, 3) for x in (load(out / f"dec_rel_{i}.json") or []) if x.get("tps")]
    can_d = [x["tps"] for i in (1, 2, 3) for x in (load(out / f"dec_cand_{i}.json") or []) if x.get("tps")]
    if len(rel_d) >= 3 and len(can_d) >= 3:
        lo, hi = min(rel_d), max(rel_d)
        med_r, med_c = statistics.median(rel_d), statistics.median(can_d)
        spread = hi - lo
        within = abs(med_c - med_r) <= max(spread, 0.01 * med_r)
        ok &= within
        lines.append(f"single-user decode: release {med_r:.2f} tok/s (A/A {lo:.2f}-{hi:.2f}), candidate {med_c:.2f} tok/s "
                     f"(reps {', '.join(f'{x:.2f}' for x in can_d)}) -> {'within A/A' if within else 'OUTSIDE A/A'}")
    else:
        void = True
        lines.append("single-user decode: fewer than 3 reps per arm -> VOID")

    for s in lines:
        print(s)
    verdict = "VOID" if void else ("PASS" if ok else "FAIL")
    print(f"VERDICT {verdict}")
    return {"PASS": 0, "FAIL": 1, "VOID": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
