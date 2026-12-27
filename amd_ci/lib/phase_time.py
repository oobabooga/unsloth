#!/usr/bin/env python3
"""Run a setup command with its output in a log, and print where its time went to the step log.

The install log is an artifact, so a scan of the run logs could not see which part of `install.sh` took the
time (scan 12-12: install.sh took 34-38 s with or without the per-machine cache, 67-76 s on a cold cache, and
nothing said why). This keeps the whole output in --log, each line stamped with the seconds since the start,
and prints to stdout:

  phase: <label> total 36.2 s (exit 0)
  phase: <label> tool timings: uv's own `Resolved / Prepared / Installed ... in Xs` lines, pip's `Successfully`
  phase: <label> slowest: the lines that preceded the longest silences (what was running), longest first

Exit code = the command's. Never fails on its own account: a log that cannot be written still runs the
command (output to stdout).

  python3 amd_ci/lib/phase_time.py --log out/install.log --label install.sh -- bash install.sh --local
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time

TOOL_LINE = re.compile(r"(?:Resolved|Prepared|Installed|Uninstalled|Audited|Downloaded|Built|Bytecode compiled)"
                       r" .*\bin [0-9.]+m?s\b|Successfully installed ")
TOP = 6
MIN_GAP_S = 1.0


def summarize(stamped: list[tuple[float, str]], total: float, label: str, rc: int, top: int = TOP) -> list[str]:
    """The phase lines for (seconds since start, line) pairs. Pure: selftest drives it directly."""
    out = [f"phase: {label} total {total:.1f} s (exit {rc}, {len(stamped)} output lines)"]
    tools = [line.strip() for _, line in stamped if TOOL_LINE.search(line)]
    for t in tools[-12:]:
        out.append(f"phase: {label} tool: {t[:160]}")
    gaps = []
    for i, (t, line) in enumerate(stamped):
        nxt = stamped[i + 1][0] if i + 1 < len(stamped) else total
        if nxt - t >= MIN_GAP_S:
            gaps.append((nxt - t, t, line.strip()))
    if stamped and stamped[0][0] >= MIN_GAP_S:
        gaps.append((stamped[0][0], 0.0, "(before the first output line)"))
    for g, t, line in sorted(gaps, reverse = True)[:top]:
        out.append(f"phase: {label} slowest: {g:6.1f} s after +{t:.1f} s: {line[:160]}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    ap.add_argument("--log", required = True)
    ap.add_argument("--label", default = "setup")
    ap.add_argument("cmd", nargs = argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command after --")
    try:
        log = open(a.log, "w", encoding = "utf-8", errors = "replace")
    except OSError as e:
        print(f"phase: cannot write {a.log} ({e}); output goes here", flush = True)
        log = sys.stdout
    t0 = time.monotonic()
    stamped: list[tuple[float, str]] = []
    p = subprocess.Popen(cmd, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True,
                         encoding = "utf-8", errors = "replace", bufsize = 1)
    assert p.stdout is not None
    for line in p.stdout:
        t = time.monotonic() - t0
        stamped.append((t, line.rstrip("\n")))
        log.write(f"[+{t:7.1f}s] {line}")
        log.flush()
    rc = p.wait()
    total = time.monotonic() - t0
    if log is not sys.stdout:
        log.close()
    for line in summarize(stamped, total, a.label, rc):
        print(line, flush = True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
