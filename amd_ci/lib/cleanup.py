#!/usr/bin/env python3
"""Stop every process this job left running under its work root (Linux; an `if: always()` step).

A `setsid` server, a fixture or a probe's child survives its step, keeps VRAM, ports and open files,
and on a runner box that hosts the next job it moves that job's numbers. Kill by what the process
IS (its cwd, executable or command line under --root), never by `pkill -f <pattern>`, whose pattern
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


def leftovers(root: str, proc: Path = Path("/proc")) -> list[tuple[int, str]]:
    root = os.path.realpath(root)
    keep = _ancestors()
    out = []
    for d in proc.iterdir():
        if not d.name.isdigit() or int(d.name) in keep:
            continue
        hit = ""
        for link in ("cwd", "exe"):
            try:
                target = os.path.realpath(os.readlink(d / link))
            except OSError:
                continue
            if target == root or target.startswith(root + os.sep):
                hit = f"{link} {target}"
                break
        if not hit:
            try:
                cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            except OSError:
                continue
            if root + os.sep in cmd:
                hit = f"cmdline {cmd[:200]}"
        if hit:
            out.append((int(d.name), hit))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default = "")
    ap.add_argument("--grace-s", type = float, default = 5.0)
    args = ap.parse_args()
    # An empty or near-root path would match everything on the box.
    if len(os.path.realpath(args.root or "/")) < 8:
        print(f"cleanup: refusing root {args.root!r} (empty or too short); nothing stopped")
        return 0
    if not Path("/proc").is_dir():
        print("cleanup: no /proc (not Linux); nothing stopped")
        return 0
    found = leftovers(args.root)
    for pid, why in found:
        print(f"stopping {pid}: {why}")
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.time() + args.grace_s
    while found and time.time() < deadline:
        found = [(p, w) for p, w in found if Path(f"/proc/{p}").exists()]
        time.sleep(0.5)
    for pid, _ in found:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    print(f"cleanup: {len(found)} killed after the grace period" if found else "cleanup: nothing left running")
    return 0


if __name__ == "__main__":
    sys.exit(main())
