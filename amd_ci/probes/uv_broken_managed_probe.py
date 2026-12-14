#!/usr/bin/env python3
"""Probe: does this checkout's Resolve-UvManagedPython recover a uv store whose python.exe is gone?

Real uv 0.13.5, real CPython download, store path with a space. Observes only.
"""
from __future__ import annotations

import argparse, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

UV_VERSION = "0.13.5"


def run(cmd, env, timeout = 600):
    r = subprocess.run(cmd, env = env, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = timeout)
    return {"rc": r.returncode, "out": r.stdout[-2000:], "err": r.stderr[-2000:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state, "os": sys.platform}
    work = Path(tempfile.mkdtemp(prefix = f"uvprobe-{args.state}-", dir = os.environ.get("RUNNER_TEMP")))
    try:
        arch = "aarch64" if os.environ.get("PROCESSOR_ARCHITECTURE", "").upper() == "ARM64" else "x86_64"
        key = f"cpython-3.13-windows-{arch}-none"
        tools = work / "uvtool"
        obs["pip_uv"] = run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(tools), f"uv=={UV_VERSION}"], dict(os.environ))
        uv = next(iter(tools.rglob("uv.exe")), None)
        if uv is None:
            obs["error"] = "no uv.exe"
            return 0
        store = work / "my store" / "python"
        store.mkdir(parents = True)
        env = dict(os.environ, UV_PYTHON_INSTALL_DIR = str(store), UV_CACHE_DIR = str(work / "cache"), COLUMNS = "40", NO_COLOR = "1")
        for k in ("UV_PYTHON_PREFERENCE", "UV_PYTHON_INSTALL_MIRROR", "_UNSLOTH_MIRROR_SPARE"):
            env.pop(k, None)
        obs["uv_version"] = run([str(uv), "--version"], env)["out"].strip()
        obs["install"] = run([str(uv), "python", "install", "--no-bin", "--no-registry", key], env)
        deleted = []
        for exe in store.glob("cpython-3.13*/**/python.exe"):
            exe.unlink()
            deleted.append(str(exe.relative_to(store)))
        obs["deleted"] = deleted
        obs["plain_reinstall"] = run([str(uv), "python", "install", "--no-bin", "--no-registry", key], env)
        obs["find_before"] = run([str(uv), "python", "find", "--system", "--managed-python", key], env)
        src = (args.checkout / "install.ps1").read_text(encoding = "utf-8")
        def fn(name):
            m = re.search(rf"    function {re.escape(name)} \{{.*?\n    \}}\n", src, flags = re.DOTALL)
            return m.group(0) if m else f"# missing {name}\n"
        a = src.find("    if ($PSVersionTable.PSEdition -ne 'Core' -and $env:SystemRoot) {")
        setup = src[a : src.index("    # Same UTF-8 invariant", a)] if a >= 0 else ""
        script = setup + f"""
$ErrorActionPreference = "Stop"
function Invoke-InstallCommand {{
    param([ScriptBlock]$Command, [string]$Label, [switch]$NoMirror)
    $ErrorActionPreference = "Continue"
    $global:LASTEXITCODE = 0
    & $Command 2>&1 | ForEach-Object {{ [Console]::Error.WriteLine("[$Label] $_") }}
    return [int]$LASTEXITCODE
}}
$PythonSkip = @()
$script:UvExe = '{uv}'
function Write-StudioLine {{ param([string]$Message, [string]$ForegroundColor) [Console]::Error.WriteLine($Message) }}
function substep {{ param([string]$Message, [string]$Color) [Console]::Error.WriteLine("substep: $Message") }}
function Redact-InstallOutput {{ param($Text) $Text }}
{fn("Test-ApplicationControlBlock")}
{fn("Invoke-PythonSelectionProbe")}
{fn("Resolve-UvManagedPython")}
$r = Resolve-UvManagedPython -Minor "3.13" -Arch "{'arm64' if arch == 'aarch64' else 'x86_64'}"
if ($r) {{ $r | ConvertTo-Json -Compress }} else {{ 'null' }}
"""
        ps = work / "probe.ps1"
        ps.write_text(script, encoding = "utf-8-sig")
        res = run(["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(ps)], env, timeout = 900)
        obs["resolve"] = res
        line = (res["out"].strip().splitlines() or ["null"])[-1]
        try:
            obs["resolved"] = json.loads(line)
        except ValueError:
            obs["resolved"] = None
        path = (obs["resolved"] or {}).get("Path") if isinstance(obs["resolved"], dict) else None
        obs["resolved_path"] = path
        obs["interpreter_runs"] = bool(path) and run([path, "-c", "import sys; print(sys.version)"], env)["rc"] == 0
        obs["find_after"] = run([str(uv), "python", "find", "--system", "--managed-python", key], env)
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
    finally:
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        shutil.rmtree(work, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
