#!/usr/bin/env python3
"""Probe: what an outer `& script.ps1 2>&1` captures from a nested native's stderr, per shell and variant."""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

VARIANTS = {
    "plain": "& $env:PROBE_PYTHON -c 'import sys; print(\"os error 4551 MARK\", file=sys.stderr)'\nexit 2",
    "redir_write_output": "& $env:PROBE_PYTHON -c 'import sys; print(\"os error 4551 MARK\", file=sys.stderr)' 2>&1 | Write-Output\nexit 2",
    "redir_only": "& $env:PROBE_PYTHON -c 'import sys; print(\"os error 4551 MARK\", file=sys.stderr)' 2>&1\nexit 2",
    "write_error": "Write-Error 'os error 4551 MARK'\nexit 2",
    "write_output": "Write-Output 'os error 4551 MARK'\nexit 2",
}
OUTER = r"""
$ErrorActionPreference = "Stop"
function Probe { param($Exe)
    $ErrorActionPreference = "Continue"
    $global:LASTEXITCODE = 0
    $out = @(); $failed = $false
    try { $out = @(& $Exe 2>&1); $code = $global:LASTEXITCODE } catch { $out += $_; $code = 1; $failed = $true }
    $items = @($out | ForEach-Object { @{ type = $_.GetType().FullName; id = $(if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.FullyQualifiedErrorId } else { '' }); text = "$_" } })
    @{ code = $code; failed = $failed; items = $items } | ConvertTo-Json -Compress -Depth 4
}
Probe $env:FAKE
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    obs: dict = {"state": a.state}
    work = Path(tempfile.mkdtemp(dir = os.environ.get("RUNNER_TEMP")))
    try:
        for shell in [s for s in ("powershell.exe", "pwsh.exe") if shutil.which(s)]:
            for name, body in VARIANTS.items():
                ps = work / f"{name}.ps1"
                ps.write_text(body, encoding = "utf-8")
                env = dict(os.environ, PROBE_PYTHON = sys.executable, FAKE = str(ps))
                r = subprocess.run([shell, "-NoProfile", "-NonInteractive", "-Command", OUTER], env = env, capture_output = True, text = True, timeout = 120)
                obs[f"{shell}:{name}"] = {"rc": r.returncode, "stdout": r.stdout[-1500:], "stderr": r.stderr[-800:]}
        # The real failing test, head tree, verbose.
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-o", "addopts=", str(a.checkout / "tests/python/test_windows_uv_managed_python.py"), "-k", "only_an_installed and 4551"], capture_output = True, text = True, timeout = 900, cwd = a.checkout)
        obs["pytest"] = {"rc": r.returncode, "tail": r.stdout[-3000:]}
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
    a.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
