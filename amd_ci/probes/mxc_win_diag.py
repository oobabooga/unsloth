"""Windows MXC diagnostics for the two native tests that fail on some boxes. CPU only, never elevates.

python mxc_win_diag.py --repo <checkout> --out diag.json
Runs with UNSLOTH_STUDIO_HOME pointing at a Studio home that already holds an installed MXC runtime.
Records: the host session / window station, each PowerShell on PATH (alias or not) and the full
output of its live MXC Terminal probe, and the full output of Win32k (user32) calls made inside the
container, with Studio's UI policy and with a permissive "desktop" UI isolation for comparison.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback


def _station_facts() -> dict:
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error = True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    user32.GetProcessWindowStation.restype = wintypes.HANDLE
    user32.GetThreadDesktop.restype = wintypes.HANDLE
    user32.GetThreadDesktop.argtypes = [wintypes.DWORD]
    user32.GetUserObjectInformationW.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                 wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]

    def name(handle):
        buf = ctypes.create_unicode_buffer(256)
        need = wintypes.DWORD()
        ok = user32.GetUserObjectInformationW(handle, 2, buf, ctypes.sizeof(buf), ctypes.byref(need))
        return buf.value if ok else f"error {ctypes.get_last_error()}"

    class FLAGS(ctypes.Structure):
        _fields_ = [("fInherit", wintypes.BOOL), ("fReserved", wintypes.BOOL), ("dwFlags", wintypes.DWORD)]

    station = user32.GetProcessWindowStation()
    flags = FLAGS()
    need = wintypes.DWORD()
    ok = user32.GetUserObjectInformationW(station, 1, ctypes.byref(flags), ctypes.sizeof(flags), ctypes.byref(need))
    session = wintypes.DWORD()
    kernel32.ProcessIdToSessionId(os.getpid(), ctypes.byref(session))
    return {
        "session_id": session.value,
        "console_session_id": kernel32.WTSGetActiveConsoleSessionId(),
        "window_station": name(station),
        "window_station_visible": bool(flags.dwFlags & 1) if ok else f"error {ctypes.get_last_error()}",
        "desktop": name(user32.GetThreadDesktop(kernel32.GetCurrentThreadId())),
        "screen": [user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)],
        "elevated": bool(ctypes.windll.shell32.IsUserAnAdmin()),
        "whoami": subprocess.run(["whoami"], capture_output = True, text = True).stdout.strip(),
        "sessionname": os.environ.get("SESSIONNAME"),
    }


UI_DETAIL = (
    "import ctypes, json, os\n"
    "out = {}\n"
    "try:\n"
    "    u = ctypes.WinDLL('user32', use_last_error=True)\n"
    "    out['load'] = 'ok'\n"
    "    out['metrics'] = [u.GetSystemMetrics(0), u.GetSystemMetrics(1)]\n"
    "    out['metrics_error'] = ctypes.get_last_error()\n"
    "    u.GetProcessWindowStation.restype = ctypes.c_void_p\n"
    "    out['station_handle'] = bool(u.GetProcessWindowStation())\n"
    "except Exception as exc:\n"
    "    out['load'] = repr(exc)\n"
    "print('UI_DETAIL=' + json.dumps(out))\n"
)
UI_TEST = (
    "import ctypes\n"
    "value = ctypes.WinDLL('user32', use_last_error=True).GetSystemMetrics(0)\n"
    "assert value > 0\n"
    "print('UNSLOTH_MXC_UI_CALL_SUCCEEDED', value)\n"
)


def _record(tools) -> dict:
    record = getattr(tools, "_last_tool_execution_record", None)
    if record is None:
        return {}
    return {k: str(getattr(record, k, None)) for k in ("backend", "backend_tier", "execution_status",
                                                       "completion_status", "cleanup_status")}


def _ui(tools, mxc_policy, label: str, permissive: bool) -> dict:
    original = mxc_policy._studio_ui_policy
    if permissive:
        def wide():
            policy = original()
            policy["processContainer"]["ui"].update(isolation = "desktop", desktopSystemControl = True)
            return policy
        mxc_policy._studio_ui_policy = wide
    try:
        result = {}
        for name, code in (("test_probe", UI_TEST), ("detail", UI_DETAIL)):
            try:
                text = tools._python_exec(code, None, 30, f"__LOCALID_diag_{label}_{name}",
                                          tool_execution_mode = "required")
            except Exception:  # noqa: BLE001
                text = "EXC " + traceback.format_exc()[-1500:]
            result[name] = {"output": text[-3000:], "record": _record(tools)}
        return result
    finally:
        mxc_policy._studio_ui_policy = original


def _alias_target(path: str) -> str | None:
    """The program a Store app execution alias (IO_REPARSE_TAG_APPEXECLINK) starts, or None."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.DeviceIoControl.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    # FILE_READ_ATTRIBUTES; FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS opens the link itself.
    handle = kernel32.CreateFileW(path, 0x80, 0x7, None, 3, 0x00200000 | 0x02000000, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        return None
    try:
        buffer = ctypes.create_string_buffer(16 * 1024)
        returned = wintypes.DWORD()
        # FSCTL_GET_REPARSE_POINT
        if not kernel32.DeviceIoControl(
            handle, 0x000900A8, None, 0, buffer, len(buffer), ctypes.byref(returned), None
        ):
            return None
    finally:
        kernel32.CloseHandle(handle)
    data = buffer.raw[: returned.value]
    if len(data) < 12 or int.from_bytes(data[:4], "little") != 0x8000001B:
        return None
    # After the reparse header and a version word: package family, app id, target program, app type.
    fields = data[12:].decode("utf-16-le", errors = "replace").split("\0")
    target = fields[2] if len(fields) > 2 else ""
    return target if os.path.isabs(target) else None


def _shell(mxc_probe, mxc_adapter, selected: str) -> dict:
    out: dict = {"path": selected}
    try:
        st = os.lstat(selected)
        out["attributes"] = hex(st.st_file_attributes)
        out["reparse_tag"] = hex(getattr(st, "st_reparse_tag", 0))
    except OSError as exc:
        out["lstat"] = repr(exc)
    try:
        out["realpath"] = os.path.realpath(selected)
    except OSError as exc:
        out["realpath"] = repr(exc)
    host = subprocess.run([selected, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command",
                           "$PSVersionTable.PSVersion.ToString(); [Environment]::ProcessPath"],
                          capture_output = True, text = True, timeout = 120)
    out["host_run"] = {"rc": host.returncode, "stdout": host.stdout[-800:], "stderr": host.stderr[-800:]}
    seen: dict = {}
    real_spawn = mxc_adapter.spawn
    real_result = mxc_adapter.completion_result

    def spawn(request, **kw):
        proc = real_spawn(request, **kw)
        communicate = proc.communicate

        def wrapped(*a, **k):
            value = communicate(*a, **k)
            seen["output"] = (value[0] or "")[-4000:]
            return value
        proc.communicate = wrapped
        return proc

    def result(proc):
        value = real_result(proc)
        seen["completion"] = {k: repr(v)[:300] for k, v in dict(value).items()}
        seen["returncode"] = proc.returncode
        return value

    mxc_adapter.spawn, mxc_adapter.completion_result = spawn, result
    try:
        ok, reason = mxc_probe.probe(selected, execution_kind = "terminal", force = True)
    except Exception:  # noqa: BLE001
        ok, reason = False, "EXC " + traceback.format_exc()[-1500:]
    finally:
        mxc_adapter.spawn, mxc_adapter.completion_result = real_spawn, real_result
    out["mxc_probe"] = {"available": ok, "reason": reason, **seen}
    return out


def main() -> int:
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required = True)
    ap.add_argument("--out", required = True)
    ARGS = ap.parse_args()
    backend = Path(ARGS.repo) / "studio" / "backend"
    sys.path.insert(0, str(backend))
    os.chdir(backend)
    diag: dict = {}
    try:
        diag["host"] = _station_facts()
    except Exception:  # noqa: BLE001
        diag["host"] = "EXC " + traceback.format_exc()[-1500:]
    from core.inference import mxc_adapter, mxc_policy, mxc_probe, tools

    shells = {}
    for name in ("pwsh.exe", "powershell.exe"):
        selected = shutil.which(name)
        if selected is None:
            shells[name] = None
            continue
        entry = _shell(mxc_probe, mxc_adapter, selected)
        target = _alias_target(selected)
        entry["alias_target"] = target
        if isinstance(target, str) and os.path.isabs(target):
            entry["target"] = _shell(mxc_probe, mxc_adapter, target)
        shells[name] = entry
    diag["shells"] = shells
    diag["ui_studio_policy"] = _ui(tools, mxc_policy, "studio", permissive = False)
    diag["ui_desktop_isolation"] = _ui(tools, mxc_policy, "desktop", permissive = True)
    Path(ARGS.out).write_text(json.dumps(diag, indent = 1, default = repr), encoding = "utf-8")
    print("MXC_DIAG " + json.dumps(diag, default = repr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
