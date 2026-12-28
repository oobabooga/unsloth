#!/usr/bin/env python3
"""Probe: run the real Windows installer at one state and record the route it took.

Observes, never judges (criteria/install_route_no_regression.py judges). Stdlib only,
runs on the Windows AMD boxes under the harness Python. Writes JSON ONLY via --out.

Two modes:

  route   the real host (Radeon 8060S, gfx1151). `install.ps1 --local` runs to
          completion, including the ROCm torch download from repo.amd.com, bounded by
          a wall-clock timeout that kills the whole process tree. Then, in the venv the
          installer built: torch version, torch.version.hip, cuda.is_available(), the
          device name and a 1024x1024 matmul checked against the CPU; then the
          product's own `unsloth studio update --local`, bounded, with its exit code and
          the torch tag line setup.ps1 prints.

  hybrid  a job-local fake `nvidia-smi.cmd` first on PATH on top of the real AMD GPU,
          so the NVIDIA-over-AMD precedence is exercised. UNSLOTH_PYTORCH_MIRROR points
          at a dead local port and UNSLOTH_INSTALL_RETRIES=1, so the run stops right
          after the decision instead of downloading multi-GB CUDA wheels.

Isolation (the boxes are shared and persistent): a fresh UNSLOTH_STUDIO_HOME under
AMD_CI_WORK (or RUNNER_TEMP), env-override mode (which skips .lnk shortcuts and user
PATH edits in install.ps1), uv's install dir / python dir / PATH edit redirected into
the work root, and APPDATA / LOCALAPPDATA pointed at job-local directories for the
installer's process tree. Studio processes left running under the studio home are
stopped by PID at the end.

Marker strings parsed (install.ps1 at 71e4133bc):
  step "gpu" <value>                       -> "  gpu            <value>"   (function step, label padded to 15)
  substep "installing PyTorch from <url>..."   ROCm and XPU arms
  substep "installing PyTorch (<url>)..."      CUDA / CPU arm
  "<arch> -- AMD repo.amd.com index selected"  arch fallback
  [TAURI:DIAG] ... gpu_branch=X torch_index_family=Y   (only under --tauri)
studio/setup.ps1 (update):
  "installing PyTorch (AMD ROCm, gfxNNNN)..." / "installing PyTorch with CUDA support (cuNNN)..."
  "installing PyTorch (Intel XPU)..." / "installing PyTorch (CPU-only)..."
  "GPU ROCm PyTorch installed (gfxNNNN)"
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

IS_WINDOWS = platform.system() == "Windows"

# ── Parsing (pure functions, exercised offline) ──────────────────────────────

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# `step` pads the label to 15 columns and indents by two: "  gpu            <value>".
_GPU_STEP = re.compile(r"^\s{0,4}gpu\s{2,}(\S.*?)\s*$")
_TORCH_FROM = re.compile(r"installing PyTorch from (\S+?)\.{3}")
_TORCH_PAREN = re.compile(r"installing PyTorch \((https?://[^\s)]+)\)\.{3}")
_GFX = re.compile(r"\b(gfx[0-9]{3,4}[a-z]?)\b", re.I)
_AMD_INDEX_SELECTED = re.compile(r"(gfx[0-9]{3,4}[a-z]?)[^\n]*AMD repo\.amd\.com index selected", re.I)
_TAURI_DIAG = re.compile(r"gpu_branch=(\S+)\s+torch_index_family=(\S+)")
_UPDATE_TAG_PATTERNS = (
    (re.compile(r"installing PyTorch \(AMD ROCm, (gfx[0-9a-z]+)\)"), "rocm:{0}"),
    (re.compile(r"GPU ROCm PyTorch installed \((gfx[0-9a-z]+)\)"), "rocm:{0}"),
    (re.compile(r"installing PyTorch with CUDA support \((cu\d+)\)"), "{0}"),
    (re.compile(r"installing PyTorch \(Intel XPU\)"), "xpu"),
    (re.compile(r"installing PyTorch \(CPU-only\)"), "cpu"),
)


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text).replace("\r", "")


def index_leaf(url: str | None) -> str:
    """Mirror of install.ps1 Get-TorchIndexLeafName: last path segment, query stripped."""
    if not url:
        return ""
    return re.split(r"[?#]", url, maxsplit = 1)[0].rstrip("/").split("/")[-1].lower()


def family_of(url: str | None) -> str | None:
    leaf = index_leaf(url)
    if not leaf:
        return None
    if leaf.startswith("gfx") or leaf.startswith("rocm"):
        return "rocm"
    if re.fullmatch(r"cu\d+", leaf):
        return leaf
    if leaf in ("cpu", "xpu"):
        return leaf
    return f"other:{leaf}"


def parse_install_transcript(text: str) -> dict:
    lines = strip_ansi(text).splitlines()
    gpu_lines = [m.group(1) for ln in lines if (m := _GPU_STEP.match(ln))]
    urls: list[str] = []
    for ln in lines:
        m = _TORCH_FROM.search(ln) or _TORCH_PAREN.search(ln)
        if m:
            urls.append(m.group(1))
    # The last gpu step is the decision (an ARM64 NVIDIA arm can print one earlier).
    gpu_line = gpu_lines[-1] if gpu_lines else None
    gfx = None
    if gpu_line and (m := _GFX.search(gpu_line)):
        gfx = m.group(1).lower()
    if gfx is None:
        for ln in lines:
            m = _AMD_INDEX_SELECTED.search(ln)
            if m:
                gfx = m.group(1).lower()
                break
    if gfx is None:
        for ln in lines:
            if "Detected:" in ln and (m := _GFX.search(ln)):
                gfx = m.group(1).lower()
                break
    diag = None
    for ln in lines:
        if "[TAURI:DIAG]" in ln and (m := _TAURI_DIAG.search(ln)):
            diag = {"gpu_branch": m.group(1), "torch_index_family": m.group(2)}
    url = urls[0] if urls else None
    return {
        "gpu_line": gpu_line,
        "gpu_lines": gpu_lines,
        "gfx": gfx,
        "torch_index_url": url,
        "torch_index_urls": urls,
        "family": family_of(url),
        "index_leaf": index_leaf(url) or None,
        "tauri_diag": diag,
        "error_lines": [ln.strip() for ln in lines if "[ERROR]" in ln][:10],
    }


def parse_update_transcript(text: str) -> dict:
    lines = strip_ansi(text).splitlines()
    tag_lines: list[str] = []
    tag = None
    for ln in lines:
        for rx, fmt in _UPDATE_TAG_PATTERNS:
            m = rx.search(ln)
            if m:
                tag_lines.append(ln.strip())
                if tag is None:
                    tag = fmt.format(*(g.lower() for g in m.groups()))
                break
    return {"torch_tag": tag, "tag_lines": tag_lines[:10],
            "gpu_line": next((m.group(1) for ln in lines if (m := _GPU_STEP.match(ln))), None),
            "error_lines": [ln.strip() for ln in lines if "[ERROR]" in ln][:10]}


# ── Execution ────────────────────────────────────────────────────────────────

FAKE_SMI = r"""@echo off
rem Job-local fake nvidia-smi for the hybrid (NVIDIA over a real AMD GPU) route.
rem Dispatches on %* rather than %1: cmd splits `--query-gpu=a,b` at '=' and ','.
setlocal EnableExtensions DisableDelayedExpansion
if defined AMD_CI_FAKE_SMI_LOG >>"%AMD_CI_FAKE_SMI_LOG%" echo(ARGS %*
if "%~1"=="" goto banner
echo(%*| findstr /c:"driver_version" >nul && goto csv
echo(%*| findstr /c:"compute_cap" >nul && goto cap
echo(%*| findstr /c:"uuid" >nul && goto uuid
if /i "%~1"=="-L" goto list
goto banner
:list
echo GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-5e1c0a57-9e0f-4a4e-9c1d-2f6d3b7a8c90)
exit /b 0
:csv
echo NVIDIA GeForce RTX 4090, 8.9, 572.16
exit /b 0
:cap
echo 8.9
exit /b 0
:uuid
echo GPU-5e1c0a57-9e0f-4a4e-9c1d-2f6d3b7a8c90
exit /b 0
:banner
echo NVIDIA-SMI 572.16                 Driver Version: 572.16         CUDA Version: 12.8
echo GPU  Name                          Driver-Model
echo   0  NVIDIA GeForce RTX 4090        WDDM
exit /b 0
"""

TORCH_SNIPPET = r"""
import json, sys, time
out = sys.argv[1]
r = {"ok": False}
try:
    t0 = time.time()
    import torch
    r["import_s"] = round(time.time() - t0, 1)
    r["torch"] = torch.__version__
    r["hip"] = getattr(torch.version, "hip", None)
    r["cuda_version"] = getattr(torch.version, "cuda", None)
    r["cuda_available"] = bool(torch.cuda.is_available())
    if r["cuda_available"]:
        r["device_count"] = torch.cuda.device_count()
        r["device_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        r["gcn_arch"] = getattr(props, "gcnArchName", None)
        torch.backends.cuda.matmul.allow_tf32 = False
        g = torch.Generator().manual_seed(0)
        a = torch.randn(1024, 1024, generator = g, dtype = torch.float32)
        b = torch.randn(1024, 1024, generator = g, dtype = torch.float32)
        ref = a @ b
        got = (a.cuda() @ b.cuda()).cpu()
        torch.cuda.synchronize()
        r["matmul_max_abs_diff"] = float((got - ref).abs().max())
        r["matmul_finite"] = bool(torch.isfinite(got).all())
        r["matmul_ok"] = r["matmul_finite"] and r["matmul_max_abs_diff"] < 1e-2
    r["ok"] = True
except BaseException as e:
    r["error"] = f"{type(e).__name__}: {e}"[:500]
with open(out, "w", encoding = "utf-8") as fh:
    json.dump(r, fh)
"""


def kill_tree(pid: int) -> None:
    if IS_WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                       stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def run_bounded(cmd: list[str], cwd: Path, env: dict, log: Path, timeout_s: int) -> dict:
    t0 = time.time()
    timed_out = False
    with open(log, "wb") as fh:
        try:
            proc = subprocess.Popen(cmd, cwd = str(cwd), env = env, stdout = fh,
                                    stderr = subprocess.STDOUT, stdin = subprocess.DEVNULL)
        except OSError as e:
            return {"rc": None, "timed_out": False, "duration_s": 0.0,
                    "spawn_error": f"{type(e).__name__}: {e}"}
        try:
            rc = proc.wait(timeout = timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_tree(proc.pid)
            try:
                rc = proc.wait(timeout = 60)
            except subprocess.TimeoutExpired:
                rc = None
    return {"rc": rc, "timed_out": timed_out, "duration_s": round(time.time() - t0, 1)}


def read_log(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8", errors = "replace")
    except OSError:
        return ""


def stop_processes_under(root: Path) -> list[int]:
    """Stop, by PID, any process whose executable lives under `root`."""
    if not IS_WINDOWS:
        return []
    ps = ("$r = [IO.Path]::GetFullPath($env:AMD_CI_KILL_ROOT).TrimEnd('\\') + '\\'; "
          "Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and "
          "$_.ExecutablePath.StartsWith($r, [StringComparison]::OrdinalIgnoreCase) } | "
          "ForEach-Object { $_.ProcessId }")
    env = dict(os.environ, AMD_CI_KILL_ROOT = str(root))
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
                           capture_output = True, encoding = "utf-8", errors = "replace",
                           timeout = 120, env = env)
    except Exception:  # noqa: BLE001
        return []
    pids = [int(x) for x in r.stdout.split() if x.strip().isdigit()]
    for pid in pids:
        kill_tree(pid)
    return pids


def work_root() -> Path:
    for name in ("AMD_CI_WORK", "RUNNER_TEMP", "TEMP", "TMPDIR"):
        v = os.environ.get(name)
        if v:
            return Path(v)
    raise SystemExit("no AMD_CI_WORK / RUNNER_TEMP / TEMP / TMPDIR: refusing to guess a work root")


def build_env(root: Path, tag: str, home: Path, mode: str) -> tuple[dict, dict]:
    env = dict(os.environ)
    # Anything that would pin or redirect the decision under test.
    for name in ("STUDIO_HOME", "UNSLOTH_HOME", "UNSLOTH_PORTABLE", "UNSLOTH_TORCH_INDEX_URL",
                 "UNSLOTH_TORCH_INDEX_FAMILY", "UNSLOTH_ROCM_GFX_ARCH", "UNSLOTH_PYTORCH_MIRROR",
                 "UNSLOTH_ROCM_WINDOWS_MIRROR", "UNSLOTH_INSTALL_RETRIES", "UV_CACHE_DIR",
                 "STUDIO_LOCAL_REPO", "UNSLOTH_NO_TORCH", "VIRTUAL_ENV"):
        env.pop(name, None)
    appdata = root / f"appdata_{tag}"
    for sub in ("Roaming", "Local"):
        (appdata / sub).mkdir(parents = True, exist_ok = True)
    env.update({
        "UNSLOTH_STUDIO_HOME": str(home),
        "UNSLOTH_PYTHON": "3.12",
        "UNSLOTH_SKIP_AUTOSTART": "1",
        "NO_COLOR": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        # Keep uv, its managed Pythons and any PATH edit inside the job.
        "UV_INSTALL_DIR": str(root / f"uvbin_{tag}"),
        "UV_NO_MODIFY_PATH": "1",
        "UV_PYTHON_INSTALL_DIR": str(root / f"uvpython_{tag}"),
        "APPDATA": str(appdata / "Roaming"),
        "LOCALAPPDATA": str(appdata / "Local"),
    })
    extra: dict = {}
    if mode == "hybrid":
        smi_dir = root / f"fakesmi_{tag}"
        smi_dir.mkdir(parents = True, exist_ok = True)
        (smi_dir / "nvidia-smi.cmd").write_text(FAKE_SMI.replace("\n", "\r\n"), encoding = "ascii")
        smi_log = smi_dir / "invocations.log"
        if smi_log.exists():
            smi_log.unlink()
        env["PATH"] = str(smi_dir) + os.pathsep + env.get("PATH", "")
        env["AMD_CI_FAKE_SMI_LOG"] = str(smi_log)
        env["UNSLOTH_PYTORCH_MIRROR"] = "http://127.0.0.1:9/whl"
        env["UNSLOTH_ROCM_WINDOWS_MIRROR"] = "http://127.0.0.1:9/rocm"
        env["UNSLOTH_INSTALL_RETRIES"] = "1"
        extra = {"fake_smi_dir": str(smi_dir), "fake_smi_log": str(smi_log)}
    return env, extra


def torch_check(py: Path, cwd: Path, env: dict, out_dir: Path, label: str) -> dict:
    snip = out_dir / f"torch_check_{label}.py"
    res = out_dir / f"torch_check_{label}.json"
    snip.write_text(TORCH_SNIPPET, encoding = "utf-8")
    if res.exists():
        res.unlink()
    run = run_bounded([str(py), str(snip), str(res)], cwd, env,
                      out_dir / f"torch_check_{label}.log", 15 * 60)
    data: dict = {"run": run}
    if res.is_file():
        try:
            data.update(json.loads(res.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            data["parse_error"] = str(e)
    else:
        data["error"] = data.get("error") or "snippet wrote no result"
    return data


def find_cli(home: Path) -> list[str] | None:
    for c in (home / "unsloth_studio" / "Scripts" / "unsloth.exe", home / "bin" / "unsloth.exe"):
        if c.is_file():
            return [str(c)]
    shim = home / "bin" / "unsloth.cmd"
    if shim.is_file():
        return ["cmd.exe", "/d", "/c", str(shim)]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--mode", choices = ("route", "hybrid"), default = "route")
    ap.add_argument("--install-timeout-min", type = float, default = 50)
    ap.add_argument("--update-timeout-min", type = float, default = 40)
    args = ap.parse_args()

    out_dir = args.out.parent
    out_dir.mkdir(parents = True, exist_ok = True)
    checkout = args.checkout.resolve()
    tag = f"{args.state}_{args.mode}"
    root = work_root()
    home = root / f"studio_{tag}"
    if home.exists():
        shutil.rmtree(home, ignore_errors = True)
    obs: dict = {"state": args.state, "mode": args.mode, "checkout": str(checkout),
                 "studio_home": str(home), "platform": platform.platform(),
                 "machine": platform.node()}
    try:
        obs["sha"] = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"],
                                    capture_output = True, encoding = "utf-8",
                                    errors = "replace").stdout.strip()
    except OSError:
        obs["sha"] = None

    env, extra = build_env(root, tag, home, args.mode)
    obs.update(extra)
    script = checkout / "install.ps1"
    obs["install_ps1_present"] = script.is_file()
    transcript = out_dir / f"install_{tag}.log"
    obs["transcript"] = transcript.name
    if not IS_WINDOWS:
        obs["error"] = "not a Windows host; install.ps1 was not run"
        args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
        return 0

    cmd = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
           str(script), "--local"]
    obs["install_cmd"] = cmd
    run = run_bounded(cmd, checkout, env, transcript, int(args.install_timeout_min * 60))
    obs.update({"install_rc": run["rc"], "timed_out": run["timed_out"],
                "duration_s": run["duration_s"]})
    if "spawn_error" in run:
        obs["spawn_error"] = run["spawn_error"]
    obs.update(parse_install_transcript(read_log(transcript)))
    obs["reached_gpu_decision"] = bool(obs.get("gpu_line"))

    if args.mode == "hybrid":
        log = Path(extra["fake_smi_log"])
        calls = read_log(log).splitlines() if log.is_file() else []
        obs["fake_smi_invocations"] = len(calls)
        obs["fake_smi_calls"] = calls[:20]

    if args.mode == "route":
        py = home / "unsloth_studio" / "Scripts" / "python.exe"
        obs["venv_python"] = str(py) if py.is_file() else None
        if py.is_file():
            obs["torch_check"] = torch_check(py, checkout, env, out_dir, tag)
        cli = find_cli(home)
        obs["cli"] = cli
        if cli:
            uenv = dict(env, STUDIO_LOCAL_REPO = str(checkout))
            ulog = out_dir / f"update_{tag}.log"
            urun = run_bounded([*cli, "studio", "update", "--local"], checkout, uenv, ulog,
                               int(args.update_timeout_min * 60))
            upd = {"rc": urun["rc"], "timed_out": urun["timed_out"],
                   "duration_s": urun["duration_s"], "transcript": ulog.name}
            upd.update(parse_update_transcript(read_log(ulog)))
            obs["update"] = upd
            if py.is_file():
                obs["torch_check_after_update"] = torch_check(py, checkout, env, out_dir,
                                                              tag + "_after_update")
        else:
            obs["update"] = {"rc": None, "error": "no unsloth CLI under the studio home"}

    obs["stopped_pids"] = stop_processes_under(home)
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
