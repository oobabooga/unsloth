#!/usr/bin/env python3
"""Generic probe: run a pytest selection in a checkout and report what happened.

Observes only. It records which tests failed, by id, so the criteria module can
compare base and head by SET rather than by count. Counts alone are misleading
whenever a PR adds tests: a PR that adds 23 tests and breaks nothing shows
"237 passed" then "1 failed, 260 passed", which reads like a regression and is
not one. That exact mistake happened before this toolkit existed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path


# "3 failed, 120 passed in 12.34s", framed or not, optionally "(0:01:02)" after the seconds.
_SUMMARY_RE = re.compile(
    r"^=*\s*(?P<counts>(?:\d+ [a-z]+(?:, )?)+) in [\d.]+s(?: \([\d:]+\))?\s*=*\s*$",
    re.M)
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def stop_tree(p) -> None:
    if os.name == "posix":
        # TERM first so pytest's teardown (fixtures stopping servers) runs; KILL what is left.
        for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 10)):
            try:
                os.killpg(p.pid, sig)
                p.wait(timeout = grace)
            except (ProcessLookupError, PermissionError):
                break
            except subprocess.TimeoutExpired:
                pass
    else:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output = True)
        try:
            p.wait(timeout = 30)
        except subprocess.TimeoutExpired:
            pass


def wait_for_pytest(p, junit: Path, limit: float, grace: float, step: float = 1.0) -> tuple:
    """(rc, note). junit is written after the last test: a process that still lives `grace` seconds later is
    stopped, and rc comes from the finished results. -1 = the suite timeout."""
    end, done = time.monotonic() + limit, None
    while p.poll() is None:
        now = time.monotonic()
        if done is None and _read_junit(junit) is not None:
            done = now
        if done is not None and now - done >= grace:
            stop_tree(p)
            r = _read_junit(junit)
            return (1 if r["n_failed"] or r["n_error"] else 0,
                    f"every test was over, but the pytest process had not ended {grace:.0f} s later; it was stopped")
        if now >= end:
            stop_tree(p)
            return -1, None
        time.sleep(step)
    return p.returncode, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--subdir", default = "studio/backend")
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--timeout", type = int, default = 900, help = "per test (pytest-timeout)")
    # The whole run, separately: a ~1000-test suite on a Windows runner takes over 17 min, which the
    # per-test limit (+120 s) used to cut off at ~95%, so every Windows run read 0 collected.
    ap.add_argument("--suite-timeout", type = int, default = 3600, help = "whole pytest run, seconds")
    ap.add_argument("--exit-grace", type = int, default = 90,
                    help = "seconds the pytest process may take to end once its junit file is complete")
    ap.add_argument("--tests", nargs = "+", required = True)
    ap.add_argument("--head-checkout", default = None,
                    help = "head checkout to carry PR-added tests from (default: the head in AMD_CI_STATE_CHECKOUTS)")
    ap.add_argument("--no-carry", action = "store_true",
                    help = "never carry the head's copy of a test absent at this state")
    args = ap.parse_args()

    workdir = Path(args.checkout) / args.subdir
    obs: dict = {"state": args.state, "workdir": str(workdir), "tests": args.tests}

    if not workdir.is_dir():
        obs["error"] = f"no such directory: {workdir}"
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0

    # Only run selections that exist at this state. A test file added by the PR
    # is absent at the base, and pytest treats that as a collection error, which
    # would look like a failure rather than an absence.
    present, absent = [], []
    for t in args.tests:
        (present if (workdir / t.split("::")[0]).exists() else absent).append(t)
    obs["absent_at_this_state"] = absent
    if not present and args.state != "head" and not args.no_carry:
        # Every selected test is new in the PR: comparing it against nothing is a run thrown away (base
        # collects 0, the gate says INCONCLUSIVE). Run the HEAD's copy against this state's code instead:
        # a test the PR's fix makes pass then fails (or errors) here, which is the comparison wanted.
        present = carry_from_head(args, workdir, absent)
        if present:
            obs["carried_from_head"] = present
            obs["note"] = ("every selected test is new at the head; the head's copies ran against this "
                           "state's code: " + ", ".join(present))
    obs["selected"] = present
    if not present:
        obs["note"] = "no selected tests exist at this state"
        if args.state != "head":
            obs["error"] = ("HARNESS: none of the selected tests exists at this state and no head copy could be "
                            "carried in, so this arm has nothing to compare (VOID, never a pass)")
        # The selection exists at the checkout root, not under --subdir: a harness fault (the wrong test root,
        # 2026-12-06 pr21740: 0 collected under studio/backend), said plainly in the gate's evidence.
        root = Path(args.checkout)
        if workdir.resolve() != root.resolve() and any((root / t.split("::")[0]).exists() for t in args.tests):
            obs["error"] = (f"HARNESS: none of {args.tests} exists under --subdir {args.subdir}, but they exist at the "
                            f"checkout root; scaffold with --test-root . (or the dir they are relative to)")
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0

    # --timeout needs the pytest-timeout plugin. Passing it unconditionally makes
    # pytest exit 4 (usage error) with EMPTY STDOUT and the reason on stderr, which
    # this probe did not capture -- so a run that executed nothing reported rc=4,
    # 0 passed, 0 failed, and the criteria called that no regression. Observed on
    # the gfx1151 runner, whose Studio venv has no pytest-timeout.
    have_timeout = subprocess.run(
        [args.python, "-c", "import pytest_timeout"],
        capture_output = True).returncode == 0
    obs["pytest_timeout_plugin"] = have_timeout
    # The junit file is the count of record: nothing the code under test prints can bury it.
    junit = args.out.resolve().with_name(args.out.stem + ".junit.xml")  # pytest runs from workdir
    junit.unlink(missing_ok = True)
    cmd = [args.python, "-m", "pytest", "-q", "-rfE", "--color=no",
           f"--junitxml={junit}", "-o", "junit_family=xunit1"]
    if have_timeout:
        cmd += ["--timeout", str(args.timeout)]
    # pytest-asyncio >= 0.24 warns on stderr about an unset loop scope at every start; set it so a real
    # collection / usage error is what the stderr tail holds (12-13: 5 rc-2 runs showed only that warning).
    if subprocess.run([args.python, "-c", "import pytest_asyncio"], capture_output = True).returncode == 0:
        cmd += ["-o", "asyncio_default_fixture_loop_scope=function"]
        obs["asyncio_loop_scope_set"] = True
    cmd += present
    obs["cmd"] = " ".join(cmd)
    # Wall-clock ceiling regardless, so a hang is still bounded without the plugin.
    # Own process group on POSIX, so a timeout also kills pytest's children (servers, xdist workers)
    # instead of leaving them on a runner that other jobs share.
    # Files, not pipes: a process that a test left behind keeps a pipe open, and communicate() then waits for it
    # until the suite timeout (12-26: three Windows runs stood on a finished base arm until the job limit).
    logs = [args.out.resolve().with_name(f"{args.out.stem}.{n}.raw") for n in ("stdout", "stderr")]
    handles = [open(f, "wb") for f in logs]
    p = subprocess.Popen(cmd, cwd = workdir, stdout = handles[0], stderr = handles[1],
                         start_new_session = os.name == "posix")
    rc, note = wait_for_pytest(p, junit, args.suite_timeout, args.exit_grace)
    if note:
        obs["exit_note"] = note
        print(f"[pytest_probe] {note}", flush = True)
    for h in handles:
        h.close()
    out, err = (f.read_text(encoding = "utf-8", errors = "replace") for f in logs)
    if rc == -1:
        err += f"\nTimeoutExpired: the whole run exceeded --suite-timeout {args.suite_timeout}s"
    out = _ANSI_RE.sub("", out or "")
    obs["rc"] = rc
    # stderr is where pytest writes usage errors. Not capturing it is what made
    # this failure invisible.
    obs["stderr_tail"] = (err or "")[-2000:]
    args.out.with_name(args.out.stem + ".stdout.txt").write_text(
        out[-5_000_000:], encoding = "utf-8")
    # Code under test can print after the summary (20 kB of atexit logging on gfx1151 made the
    # tail read 0 collected), so the summary line is searched for anywhere; junit decides.
    summaries = list(_SUMMARY_RE.finditer(out))
    summary = summaries[-1] if summaries else None
    end = summary.end() if summary else len(out)
    obs["summary_line"] = summary.group(0).strip("= \n") if summary else None
    obs["tail"] = out[max(0, end - 4000):end]
    report = out[:end]
    obs["failed"] = sorted(set(re.findall(r"^FAILED\s+(\S+)", report, re.M)))
    obs["errors"] = sorted(set(re.findall(r"^ERROR\s+(\S+)", report, re.M)))
    counts = summary.group("counts") if summary else ""
    for key, word in (("n_failed", "failed"), ("n_passed", "passed"),
                      ("n_skipped", "skipped"), ("n_error", "errors?")):
        m = re.search(rf"(\d+) {word}\b", counts)
        obs[key] = int(m.group(1)) if m else 0
    parsed = _read_junit(junit, Path(workdir).resolve())
    obs["counts_from"] = "junit" if parsed else ("summary line" if summary else "nothing")
    if parsed:
        obs.update(parsed)
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


def carry_from_head(args, workdir: Path, absent: list[str]) -> list[str]:
    """Copy the head's version of each absent test file (plus conftest.py / __init__.py files this state
    lacks on the way down from --subdir) into this state's checkout. Never overwrites a file here. Returns
    the selections now present."""
    head = args.head_checkout
    if not head:
        try:
            head = (json.loads(os.environ.get("AMD_CI_STATE_CHECKOUTS") or "{}") or {}).get("head")
        except ValueError:
            head = None
    if not head or Path(head).resolve() == Path(args.checkout).resolve():
        return []
    head_workdir = Path(head) / args.subdir
    carried = []
    for t in absent:
        rel = Path(t.split("::")[0])
        src = head_workdir / rel
        if not src.is_file():
            continue
        support = []
        for parent in [Path("."), *reversed(list(rel.parents)[:-1])]:
            for name in ("conftest.py", "__init__.py"):
                if (head_workdir / parent / name).is_file() and not (workdir / parent / name).exists():
                    support.append(parent / name)
        for f in [*support, rel]:
            dst = workdir / f
            if not dst.exists():
                dst.parent.mkdir(parents = True, exist_ok = True)
                shutil.copyfile(head_workdir / f, dst)
        carried.append(t)
    return carried


def _collected_module(cls: str, roots: list[Path]) -> tuple[str, list[str]] | None:
    """Split a junit classname into the collected test file and its classes. The classname comes from the
    node id; `file` is where the method is defined, which differs for a method inherited from another module."""
    parts = cls.split(".")
    for i in range(len(parts), 0, -1):
        rel = "/".join(parts[:i]) + ".py"
        if any((r / rel).is_file() for r in roots):
            return rel, parts[i:]
    return None


def _read_junit(path: Path, workdir: Path | None = None) -> dict | None:
    """Counts and failing node ids from pytest's junit file (xunit1, which carries `file`)."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError):
        return None
    roots = [] if workdir is None else [workdir, *list(workdir.parents)[:3]]
    res = {"n_passed": 0, "n_failed": 0, "n_skipped": 0, "n_error": 0, "failed": set(), "errors": set()}
    for case in root.iter("testcase"):
        file = (case.get("file") or "").replace("\\", "/")
        cls, name = case.get("classname") or "", case.get("name") or ""
        if file:
            module = file[:-3].replace("/", ".") if file.endswith(".py") else file
            if cls.startswith(module + ".") or cls == module:
                nodeid = "::".join([file, *([p for p in cls[len(module) + 1:].split(".") if p]), name])
            else:  # inherited from another module: identify by the collected class, never just the definition
                found = _collected_module(cls, roots)
                nodeid = "::".join([found[0], *found[1], name] if found else [file, cls, name])
        else:  # a collection error names the module, not a test
            nodeid = name
        kids = {child.tag for child in case}
        if "error" in kids:
            res["n_error"] += 1
            res["errors"].add(nodeid)
        elif "failure" in kids:
            res["n_failed"] += 1
            res["failed"].add(nodeid)
        elif "skipped" in kids:
            res["n_skipped"] += 1
        else:
            res["n_passed"] += 1
    res["failed"], res["errors"] = sorted(res["failed"]), sorted(res["errors"])
    return res


if __name__ == "__main__":
    sys.exit(main())
