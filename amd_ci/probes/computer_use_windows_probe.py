#!/usr/bin/env python3
"""Probe: time every Windows computer-use backend call and one whole screenshot call (issue 23940).

Each call runs on a worker thread with a deadline, so a hang is recorded as one rather than
killing the job. Observes only; criteria/computer_use_windows.py reports.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

DEADLINE_S = 90.0


def timed(name: str, fn, obs: dict, deadline: float = DEADLINE_S):
    box: dict = {}

    def run():
        t0 = time.monotonic()
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = f"{type(exc).__name__}: {exc}"
            box["tb"] = traceback.format_exc()[-1500:]
        box["s"] = round(time.monotonic() - t0, 3)

    th = threading.Thread(target = run, daemon = True)
    th.start()
    th.join(deadline)
    entry = {"s": box.get("s"), "hung": th.is_alive()}
    if th.is_alive():
        entry["s"] = deadline
        frames = sys._current_frames().get(th.ident)
        entry["stack"] = "".join(traceback.format_stack(frames))[-3000:] if frames else None
    if "error" in box:
        entry["error"] = box["error"]
        entry["tb"] = box["tb"]
    value = box.get("value")
    if value is not None:
        try:
            json.dumps(value)
            entry["value"] = value
        except TypeError:
            entry["value"] = repr(value)[:500]
    obs.setdefault("calls", {})[name] = entry
    return value


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "platform": sys.platform, "python": sys.version}
    backend_dir = args.checkout / "studio" / "backend"
    sys.path.insert(0, str(backend_dir))
    os.environ.setdefault("UNSLOTH_STUDIO_HOME", str(args.out.parent / f"home_{args.state}"))
    try:
        import ctypes
        sid = ctypes.c_ulong(0)
        ctypes.windll.kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(sid))
        obs["session_id"] = sid.value
        obs["stdin"] = repr(sys.stdin)
    except Exception as exc:  # noqa: BLE001
        obs["session_error"] = repr(exc)

    try:
        from core.inference.computer_use.backends.windows import WindowsBackend
        b = WindowsBackend()
    except Exception:  # noqa: BLE001
        obs["import_error"] = traceback.format_exc()[-2000:]
        args.out.write_text(json.dumps(obs, indent = 2))
        return 0

    timed("unavailable_reason", b.unavailable_reason, obs)
    displays = timed("displays", lambda: [d.__dict__ if hasattr(d, "__dict__") else repr(d) for d in b.displays()], obs)
    real = b.displays() if displays else None
    if real:
        timed("capture", lambda: list(b.capture(real[0]).size), obs)
    timed("window_stack", lambda: len(b.window_stack() or []), obs)
    timed("cursor", lambda: list(b.cursor()), obs)
    timed("seconds_since_any_input", b._seconds_since_any_input, obs)
    timed("start_names_powershell", lambda: len(b._start_names()), obs)
    timed("front_window", lambda: repr(b.front_window())[:300], obs)
    timed("front_window_cached", lambda: repr(b.front_window())[:300], obs)
    timed("resolve_app_notepad", lambda: b.resolve_app("Notepad"), obs)

    # The whole tool, as the chat runs it, with the setting on and the call approved.
    try:
        from core.inference.computer_use import policy, tool
        policy.settings = lambda: {"enabled": True, "coordinates": "auto", "allowed_apps": [], "blocked_apps": []}
        policy.host_problem = lambda: None
        from core.inference.computer_use import backends as be
        be._backend = b
        timed("needs_confirmation", lambda: policy.needs_confirmation({"action": "screenshot"}, "probe"), obs)
        timed("call_asks", lambda: policy.call_asks({"action": "screenshot"}, "probe"), obs)
        result = timed(
            "execute_screenshot",
            lambda: tool.execute_computer_tool({"action": "screenshot"}, session_id = "probe", approved = True),
            obs,
            180.0,
        )
        if isinstance(result, str):
            obs["execute_screenshot_head"] = result.split("\n__MCP_IMAGES__")[0][:600]
            obs["execute_screenshot_chars"] = len(result)
        result = timed(
            "execute_screenshot_again",
            lambda: tool.execute_computer_tool({"action": "screenshot"}, session_id = "probe", approved = True),
            obs,
            180.0,
        )
    except Exception:  # noqa: BLE001
        obs["tool_error"] = traceback.format_exc()[-2000:]
    args.out.write_text(json.dumps(obs, indent = 2, default = repr))
    print(json.dumps({k: v for k, v in obs.items() if k != "calls"}, default = repr)[:2000], file = sys.stderr)
    for name, entry in obs.get("calls", {}).items():
        print(f"{name}: {entry.get('s')}s hung={entry.get('hung')} err={entry.get('error')}", file = sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
