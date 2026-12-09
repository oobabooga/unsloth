#!/usr/bin/env python3
"""Probe: which cmd lines really wait for a key on this Windows host, and what the checkout's
_cmd_waits_for_a_key (if any) says about each. Observes only.

Runs each line as Studio's host cmd_fallback does: cmd /c, stdin DEVNULL, stdout piped,
CREATE_NO_WINDOW, in a fresh copy of the PR tests' fixture folder. A line still running
after --timeout seconds is recorded as hung and its tree is killed.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import ntpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FIXTURE = {
    "a.txt": "line 1\nline 2\nline 3\n",
    "b.txt": "line 1\nline 2\nline 3\n",
    "c.txt": "line 1\nline 2\nline 3\n",
    "a b.txt": "line 1\nline 2\nline 3\n",
    "x.one": "line 1\nline 2\nline 3\n",
    "empty.txt": "",
    "sub/s1.txt": "line 1\nline 2\nline 3\n",
    "sub/s2.txt": "line 1\nline 2\nline 3\n",
    "urensoftware/index.html": "<html>\n</html>\n",
    "urensoftware/reports.html": "<html>\n</html>\n",
}


def load_classifier(checkout: Path):
    """Exec only the classifier block of this checkout's tools.py (no backend deps)."""
    src = (checkout / "studio/backend/core/inference/tools.py").read_text(encoding = "utf-8")
    start = src.find("_CMD_OPERAND = ")
    end = src.find("def _cmd_waits_for_a_key(")
    if start < 0 or end < 0:
        return None
    end = src.find("\n\n\n", end)
    ns = {"re": re, "ntpath": ntpath}
    exec(src[start:end], ns)
    return ns["_cmd_waits_for_a_key"]


def run_one(command: str, template: Path, timeout: float) -> dict:
    work = Path(tempfile.mkdtemp(prefix = "kp_"))
    shutil.copytree(template, work, dirs_exist_ok = True)
    started = time.monotonic()
    proc = subprocess.Popen(
        ["cmd", "/c", command],
        cwd = str(work),
        stdin = subprocess.DEVNULL,
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,
        creationflags = subprocess.CREATE_NO_WINDOW,
    )
    try:
        out, _ = proc.communicate(timeout = timeout)
        hung = False
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
        )
        try:
            out, _ = proc.communicate(timeout = 10)
        except subprocess.TimeoutExpired:
            out = b""
        hung = True
    shutil.rmtree(work, ignore_errors = True)
    return {
        "command": command,
        "hung": hung,
        "rc": None if hung else proc.returncode,
        "secs": round(time.monotonic() - started, 2),
        "out_tail": (out or b"")[-200:].decode("utf-8", "replace"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--timeout", type = float, default = 8.0)
    args = ap.parse_args()

    obs: dict = {"state": args.state, "platform": sys.platform}
    cases = json.loads((Path(__file__).parent / "cmd_keypress_cases.json").read_text(encoding = "utf-8"))
    obs["needs_a_look"] = cases["needs_a_look"]
    classify = None
    try:
        classify = load_classifier(args.checkout)
    except Exception as e:  # noqa: BLE001
        obs["classifier_error"] = f"{type(e).__name__}: {e}"
    obs["has_classifier"] = classify is not None

    template = Path(tempfile.mkdtemp(prefix = "kp_fixture_"))
    for name, text in FIXTURE.items():
        (template / name).parent.mkdir(parents = True, exist_ok = True)
        (template / name).write_text(text, encoding = "utf-8")

    if sys.platform == "win32":
        with cf.ThreadPoolExecutor(max_workers = 12) as pool:
            results = list(pool.map(lambda c: run_one(c, template, args.timeout), cases["commands"]))
    else:
        results = []
        obs["error"] = "not Windows: nothing observed"
    for r in results:
        if classify is not None:
            try:
                r["refused_host"] = bool(classify(r["command"], False))
                r["refused_isolated"] = bool(classify(r["command"], True))
            except Exception as e:  # noqa: BLE001
                r["classifier_error"] = f"{type(e).__name__}: {e}"
    obs["results"] = results
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
