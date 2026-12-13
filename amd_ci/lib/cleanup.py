#!/usr/bin/env python3
"""Stop every process this job left running under its work root (Linux; an `if: always()` step).

A `setsid` server, a fixture or a probe's child survives its step, keeps VRAM, ports and open files,
and on a runner box that hosts the next job it moves that job's numbers. Kill by what the process
IS (its cwd or executable under --root, which must be $AMD_CI_WORK inside $RUNNER_TEMP), never by `pkill -f <pattern>`, whose pattern
also matches the shell running it. This process and its ancestors are never touched.

  python3 amd_ci/lib/cleanup.py --root "$AMD_CI_WORK"
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path


def _ancestors() -> set[int]:
    out, pid = set(), os.getpid()
    while pid > 1 and pid not in out:
        out.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding = "utf-8", errors = "replace")
            pid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def owned_by(pid_dir: Path, root: str) -> str:
    """Why the process lives in `root` (its cwd or executable inside it, by a real directory boundary),
    else "". A path merely MENTIONED in its command line is no ownership (a log reader is not ours)."""
    for link in ("cwd", "exe"):
        try:
            target = os.path.realpath(os.readlink(pid_dir / link))
        except OSError:
            continue
        if target == root or target.startswith(root + os.sep):
            return f"{link} {target}"
    return ""


def leftovers(root: str, proc: Path = Path("/proc")) -> list[tuple[int, str]]:
    root = os.path.realpath(root)
    keep = _ancestors()
    out = []
    for d in proc.iterdir():
        if not d.name.isdigit() or int(d.name) in keep:
            continue
        hit = owned_by(d, root)
        if hit:
            out.append((int(d.name), hit))
    return out


def managed_root(requested: str) -> str | None:
    """The root to clean, or None: it must be an existing dir strictly inside $RUNNER_TEMP and, when
    $AMD_CI_WORK is set, be that dir. Anything else (empty, /, a sibling of the runner temp) is refused."""
    temp = os.environ.get("RUNNER_TEMP", "")
    if not requested or not temp or not os.path.isabs(requested) or not os.path.isdir(requested):
        return None
    root, temp = os.path.realpath(requested), os.path.realpath(temp)
    if root == temp or not root.startswith(temp + os.sep):
        return None
    work = os.environ.get("AMD_CI_WORK", "")
    if work and os.path.realpath(work) != root:
        return None
    return root


def _signal(fds: dict[int, int], root: str, sig) -> list[int]:
    """Signal through pidfds (no PID reuse between checks and signals), rechecking ownership first."""
    sent = []
    for pid, fd in fds.items():
        if not owned_by(Path(f"/proc/{pid}"), root):
            continue
        try:
            signal.pidfd_send_signal(fd, sig)
            sent.append(pid)
        except (ProcessLookupError, PermissionError, OSError):
            continue
    return sent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default = "")
    ap.add_argument("--grace-s", type = float, default = 5.0)
    args = ap.parse_args()
    if not Path("/proc").is_dir():
        print("cleanup: no /proc (not Linux); nothing stopped")
        return 0
    root = managed_root(args.root)
    if root is None:
        print(f"cleanup: refusing root {args.root!r} (not this job's work dir under RUNNER_TEMP); nothing stopped")
        return 0
    found = leftovers(root)
    fds: dict[int, int] = {}
    for pid, why in found:
        try:
            fds[pid] = os.pidfd_open(pid)
            print(f"stopping {pid}: {why}")
        except (ProcessLookupError, PermissionError, OSError, AttributeError):
            continue
    try:
        termed = _signal(fds, root, signal.SIGTERM)
        deadline = time.time() + args.grace_s
        while termed and time.time() < deadline:
            termed = [p for p in termed if Path(f"/proc/{p}").exists()]
            time.sleep(0.5)
        killed = _signal({p: fds[p] for p in termed}, root, signal.SIGKILL)
    finally:
        for fd in fds.values():
            os.close(fd)
    print(f"cleanup: {len(killed)} killed after the grace period" if killed else
          f"cleanup: {len(fds)} stopped" if fds else "cleanup: nothing left running")
    return 0


if __name__ == "__main__":
    sys.exit(main())
