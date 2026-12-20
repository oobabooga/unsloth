"""MXC check for one Windows PC: install, probe tier, Windows sandbox suites with failure messages,
then mxc_win_diag.py. CPU only, never elevates, never opens UAC.

--simulate-api-present (test only) runs the installer with builtin_container_api_present() patched to
True in that process, so the selector picks MXC 1.3.0 on a PC without the built-in container and its
real `wxc-exec --probe` decides the one-step fallback to 1.0.1. UNSLOTH_MXC_PIN is never used for it,
because a forced pin skips that fallback.

python mxc_select_check.py --repo C:\\work\\ws33_mxc2\\repo --root C:\\work\\ws33_mxc2
Uses a fresh Studio home under <root>\\home; the owner's ~/.unsloth/studio is never touched.
Prints one `MXC_SELECT {json}` line and writes <root>\\select.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET

LIVE_FILES = (
    "tests/test_mxc_native_windows.py",
    "tests/test_mxc_windows_backend.py",
    "tests/test_mxc_read_grants_windows_acl.py",
    "tests/test_mxc_ffi_backend.py",
    "tests/test_mxc_native_escape.py",
)
DESELECT = (
    "studio/backend/tests/test_mxc_native_windows.py::test_native_mxc_powershell_variants_pass_live_terminal_controls[powershell.exe]",
    "studio/backend/tests/test_mxc_native_windows.py::test_native_git_bash_is_named_and_not_reprobed",
)
LIVE = re.compile(r"(test_mxc_native_windows|test_mxc_approved_paths|test_mxc_native_escape)\b.*::test_native_")


def host_facts() -> dict:
    facts: dict = {"machine": platform.machine(), "python": sys.version.split()[0]}
    try:
        v = sys.getwindowsversion()
        facts.update(build = v.build, product_type = v.product_type)
    except Exception as exc:  # noqa: BLE001
        facts["winver_error"] = repr(exc)
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as key:
            for name in ("UBR", "DisplayVersion", "ProductName", "EditionID", "CurrentBuild"):
                try:
                    facts[name] = winreg.QueryValueEx(key, name)[0]
                except OSError:
                    facts[name] = None
    except Exception as exc:  # noqa: BLE001
        facts["registry_error"] = repr(exc)
    try:
        import ctypes
        facts["elevated"] = bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception as exc:  # noqa: BLE001
        facts["elevated"] = repr(exc)
    return facts


def _api_set_present():
    """IsApiSetImplemented for the API set every MXC release checks, asked directly (works on any tree)."""
    try:
        import ctypes
        fn = ctypes.WinDLL("kernelbase.dll", winmode = 0x800).IsApiSetImplemented
        fn.argtypes = [ctypes.c_char_p]
        fn.restype = ctypes.c_int
        return bool(fn(b"api-win-appmodel-processmodel~securityenvironment"))
    except Exception as exc:  # noqa: BLE001
        return repr(exc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type = Path, required = True)
    ap.add_argument("--root", type = Path, required = True)
    ap.add_argument("--skip-live", action = "store_true")
    ap.add_argument("--simulate-api-present", action = "store_true")
    ap.add_argument("--diag", type = Path, help = "mxc_win_diag.py to run after the suites")
    args = ap.parse_args()
    repo = args.repo.resolve()
    root = args.root.resolve()
    home = root / "home"
    if home.exists():
        shutil.rmtree(home)
    home.mkdir(parents = True)
    env = dict(os.environ)
    for name in ("UNSLOTH_MXC_PIN", "UNSLOTH_MXC_BACKEND", "UNSLOTH_MXC_ALLOW_DACL_FALLBACK",
                 "UNSLOTH_MXC_HOST_PREP_UAC", "STUDIO_HOME"):
        env.pop(name, None)
    env["UNSLOTH_STUDIO_HOME"] = str(home)
    os.environ.clear()
    os.environ.update(env)
    out: dict = {"host": host_facts(), "repo_head": subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output = True, text = True).stdout.strip()}
    sys.path.insert(0, str(repo / "studio"))
    sys.path.insert(0, str(repo / "studio" / "backend"))
    from backend.core.inference import mxc_runtime

    release = mxc_runtime._windows_release()
    api = _api_set_present()
    if hasattr(mxc_runtime, "selection"):
        pin, reason = mxc_runtime.selection()
    else:  # a tree before the deterministic selector (the base arm)
        pin, reason = mxc_runtime.target_pin(), "target_pin() of this tree"
    out["facts"] = {"release": release, "api_set_present": api,
                    "documented_table_says": mxc_runtime.builtin_container_supported(release)}
    out["selected"] = {"pin": pin.version, "reason": reason}
    arch = mxc_runtime._expected_architecture()
    install_dir = home / "mxc-runtime" / f"windows-{arch}"
    start = time.monotonic()
    installer = [sys.executable, "-B", str(repo / "studio" / "install_mxc_prebuilt.py"), "--install-dir", str(install_dir)]
    if args.simulate_api_present:
        installer = [sys.executable, "-B", "-c",
                     "import runpy, sys; sys.path.insert(0, sys.argv[1]); import install_mxc_prebuilt as m; "
                     "m.mxc_runtime.builtin_container_api_present = lambda: True; "
                     "sys.exit(m.main(['--install-dir', sys.argv[2]]))",
                     str(repo / "studio"), str(install_dir)]
        out["simulated_api_present"] = True
    proc = subprocess.run(installer, capture_output = True, text = True, env = env, timeout = 1800)
    text = proc.stdout + proc.stderr
    out["installer"] = {"exit": proc.returncode, "seconds": round(time.monotonic() - start, 1),
                        "output": text[-2000:],
                        "packages_installed": len(re.findall(r"installed and validated|already matches", text)),
                        "fell_back": "cannot run MXC" in text}
    installed = mxc_runtime._installed_pin()
    out["installed_pin"] = installed.version if installed else None
    try:
        out["probe_tier"] = mxc_runtime.probe_tier(install_dir, pin = installed)
    except Exception:  # noqa: BLE001
        out["probe_tier"] = "error: " + traceback.format_exc()[-600:]
    demoted = mxc_runtime._demoted_marker_path()
    out["demotion_marker"] = demoted.read_text(encoding = "utf-8") if demoted.exists() else None
    if args.simulate_api_present:
        # The real selector, unpatched, in a fresh process: the recorded fallback must now pick 1.0.1 at once.
        again = subprocess.run([sys.executable, "-B", str(repo / "studio" / "install_mxc_prebuilt.py"),
                                "--install-dir", str(install_dir)], capture_output = True, text = True,
                               env = env, timeout = 1800)
        out["reinstall_unpatched"] = {"exit": again.returncode, "output": (again.stdout + again.stderr)[-1500:]}
        owner = Path(os.path.expanduser("~")) / ".unsloth" / "studio" / "mxc-runtime" / "pin-demoted.json"
        out["owner_marker_exists"] = owner.exists()
    live_env = dict(env, UNSLOTH_MXC_NATIVE_PACKAGE = str(install_dir))
    if installed is mxc_runtime.LEGACY_PIN:
        live_env.update(UNSLOTH_MXC_PIN = installed.version, UNSLOTH_MXC_ALLOW_DACL_FALLBACK = "1")
        prep = subprocess.run([sys.executable, "-B", str(repo / "studio" / "install_mxc_prebuilt.py"),
                               "--prepare-host", "--install-dir", str(install_dir)],
                              capture_output = True, text = True, env = live_env, timeout = 600)
        out["prepare_host"] = {"exit": prep.returncode, "output": (prep.stdout + prep.stderr)[-1200:]}
    if not args.skip_live:
        junit = root / "live-junit.xml"
        cmd = [sys.executable, "-B", "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider", "-q", "-rs",
               "--timeout=600", f"--junitxml={junit}"]
        for item in DESELECT:
            cmd += ["--deselect", item]
        files = [f for f in LIVE_FILES if (repo / "studio" / "backend" / f).exists()]
        files += sorted(str(p.relative_to(repo / "studio" / "backend")).replace("\\", "/")
                        for pattern in ("tests/test_mxc_*approved*.py", "tests/test_sandbox_windows*.py")
                        for p in (repo / "studio" / "backend").glob(pattern))
        start = time.monotonic()
        run = subprocess.run(cmd + files, cwd = str(repo / "studio" / "backend"), capture_output = True,
                             text = True, env = live_env, timeout = 3600)
        counts = {"passed": 0, "failed": 0, "skipped": 0, "live_passed": 0, "live_failed": 0, "live_skipped": 0}
        failures = []
        messages = {}
        try:
            for case in ET.parse(junit).getroot().iter("testcase"):
                node = f"{case.get('classname')}::{case.get('name')}"
                state = ("failed" if case.find("failure") is not None or case.find("error") is not None
                         else "skipped" if case.find("skipped") is not None else "passed")
                counts[state] += 1
                if LIVE.search(node.replace(".", "/")) or "test_native_" in node:
                    counts[f"live_{state}"] += 1
                if state == "failed":
                    failures.append(node)
                    bad = case.find("failure") if case.find("failure") is not None else case.find("error")
                    messages[node] = ((bad.get("message") or "") + "\n" + (bad.text or ""))[-2500:]
                elif state == "skipped" and "test_native_" in node:
                    messages[node] = "SKIPPED: " + (case.find("skipped").get("message") or "")[:600]
        except Exception as exc:  # noqa: BLE001
            counts["junit_error"] = repr(exc)
        out["live_tests"] = {"exit": run.returncode, "seconds": round(time.monotonic() - start, 1), **counts,
                             "failures": failures[:20], "messages": messages, "tail": (run.stdout + run.stderr)[-2500:]}
    if args.diag is not None:
        dproc = subprocess.run([sys.executable, "-B", str(args.diag), "--repo", str(repo), "--out", str(root / "diag.json")],
                               capture_output = True, text = True, env = live_env, timeout = 1200)
        try:
            out["diag"] = json.loads((root / "diag.json").read_text(encoding = "utf-8"))
        except (OSError, ValueError):
            out["diag"] = {"rc": dproc.returncode, "tail": (dproc.stdout + dproc.stderr)[-3000:]}
    if args.simulate_api_present:
        shutil.rmtree(home, ignore_errors = True)
        out["clean_state"] = {"test_home_removed": not home.exists(),
                              "owner_marker_exists": (Path(os.path.expanduser("~")) / ".unsloth" / "studio"
                                                      / "mxc-runtime" / "pin-demoted.json").exists()}
    out["elevated_after"] = host_facts().get("elevated")
    (root / "select.json").write_text(json.dumps(out, indent = 1, default = repr), encoding = "utf-8")
    print("MXC_SELECT " + json.dumps(out, default = repr))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
