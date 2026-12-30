#!/usr/bin/env python3
"""Surface a verdict in the run list, and fail the job when there is no result.

The Differential step ends in `exit 0` so that a real finding (FIX_INCOMPLETE,
a confirmed regression) is reported rather than thrown away as a broken job.
The side effect was that a run which selected zero tests and returned
INCONCLUSIVE in 90 seconds showed a green tick, and the run list is what anyone
looks at before the artifact.

So: findings keep exit 0, non-results do not. VOID and INCONCLUSIVE mean the run
produced no answer, which is the same shape as a hardware gate missing, and the
toolkit's rule there is already that it fails rather than skips.

Every call also names one OUTCOME, so a run list of red / green ticks is not all it says (2026-12-05: six
"failure" runs in a row were a harness fault, two real regressions and three diagnostic arms):

  HARNESS_ERROR     no verdict, or VOID / INCONCLUSIVE: no answer was obtained (job fails)
  REGRESSION_FOUND  REGRESSION or FIX_INCOMPLETE: a real, unwelcome answer (job stays green)
  PASS              CONFIRMED or NO_REGRESSION (job stays green)
  DIAGNOSTIC        an informational run (scaffold.py --diagnostic, or criteria DIAGNOSTIC = True) that
                    completed: whatever its verdict, it judges nothing (job stays green)

It is the annotation title, the first line appended to the step summary, and <out-dir>/outcome.json.

  python amd_ci/lib/announce.py <out-dir>
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# A verdict that means "no answer was obtained", as opposed to an unwelcome one.
NO_RESULT = {"VOID", "INCONCLUSIVE"}
# The answers differential.py emits.
RESULTS = {"CONFIRMED", "FIX_INCOMPLETE", "REGRESSION", "NO_REGRESSION"}
FOUND = {"REGRESSION", "FIX_INCOMPLETE"}
OUTCOMES = ("HARNESS_ERROR", "REGRESSION_FOUND", "PASS", "DIAGNOSTIC")


def outcome(verdict: str | None, diagnostic: bool = False) -> str:
    """The run's OUTCOME from its verdict (None = no verdict.json, or an invalid one)."""
    if verdict is None:
        return "HARNESS_ERROR"
    if diagnostic:
        return "DIAGNOSTIC"
    if verdict in NO_RESULT:
        return "HARNESS_ERROR"
    return "REGRESSION_FOUND" if verdict in FOUND else "PASS"


def is_diagnostic(path: Path) -> bool:
    """scaffold.py --diagnostic (AMD_CI_DIAGNOSTIC=1 in the job) or verdict.json's `diagnostic` flag."""
    if os.environ.get("AMD_CI_DIAGNOSTIC") == "1":
        return True
    try:
        d = json.loads(path.read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return False
    return bool(isinstance(d, dict) and d.get("diagnostic"))


def record(out_dir: Path, kind: str, verdict: str | None, why: str) -> None:
    """outcome.json beside the verdict, and the OUTCOME as the first line of this step's summary."""
    try:
        out_dir.mkdir(parents = True, exist_ok = True)
        (out_dir / "outcome.json").write_text(json.dumps({"outcome": kind, "verdict": verdict, "why": why}, indent = 2),
                                              encoding = "utf-8")
    except OSError:
        pass
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        try:
            with open(summ, "a", encoding = "utf-8") as fh:
                fh.write(f"\n**AMD CI outcome: {kind}**" + (f" (verdict {verdict})" if verdict else "") + "\n")
        except OSError:
            pass


def read_verdict(path: Path) -> tuple[str, str]:
    """(verdict, why) from a verdict.json; ValueError when it holds no verdict differential.py emits."""
    d = json.loads(path.read_text(encoding = "utf-8"))
    v = d.get("verdict") if isinstance(d, dict) else None
    if not isinstance(v, str) or v not in RESULTS | NO_RESULT:
        raise ValueError(f"missing or unknown verdict {v!r}")
    return v, str(d.get("why", ""))


def one_line(text: str) -> str:
    """`text` as the message of a workflow command: a line break would end it, and `%` starts an escape."""
    return " ".join(str(text).split()).replace("%", "%25")


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: announce.py <out-dir>", file = sys.stderr)
        return 2
    out_dir = Path(sys.argv[1])
    p = out_dir / "verdict.json"
    if not p.is_file():
        why = "the differential did not complete, so this job has no result"
        record(out_dir, "HARNESS_ERROR", None, why)
        print(f"::error title=AMD CI outcome: HARNESS_ERROR::no verdict.json under {sys.argv[1]}: {why}")
        return 1

    try:
        verdict, why = read_verdict(p)
    except (OSError, ValueError) as e:
        record(out_dir, "HARNESS_ERROR", None, f"invalid verdict.json: {e}")
        print(f"::error title=AMD CI outcome: HARNESS_ERROR::invalid verdict.json under {sys.argv[1]}: {one_line(e)}; "
              f"this job has no result")
        return 1
    kind = outcome(verdict, is_diagnostic(p))
    record(out_dir, kind, verdict, why)
    if kind == "HARNESS_ERROR":
        print(f"::error title=AMD CI outcome: HARNESS_ERROR::{verdict} - {one_line(why)}. This run produced no answer; a green "
              f"tick here would mean only that the harness executed.")
        return 1
    if kind == "DIAGNOSTIC":
        print(f"::notice title=AMD CI outcome: DIAGNOSTIC::informational run, verdict {verdict} judges nothing - {one_line(why)}")
        return 0
    level = "warning" if kind == "REGRESSION_FOUND" else "notice"
    print(f"::{level} title=AMD CI outcome: {kind}::{verdict} - {one_line(why)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
