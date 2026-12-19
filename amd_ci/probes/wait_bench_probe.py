#!/usr/bin/env python3
"""Probe: Studio's browser CPU while a chat reply is pending, for one state's checkout (issue #24446).

Installs Studio from --checkout into its own home under $RUNNER_TEMP (no torch: only the UI and a local fake
provider are used), launches it, and runs device_wait_bench.py (shipped beside this file) headless: Edge on
Windows (WebView2's engine), Chromium on Linux. Observes, per config, the browser process tree's CPU % over a
6 s window while the reply is pending, whether the reply was pending, and whether the still glass copy engaged.
Writes JSON to --out. Never judges.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = platform.system() == "Windows"
CONFIGS = "solid,liquid3d,frame_liquid3d,frame_frosted"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def clean_env() -> dict:
    # Studio is the app under test, not a probe process: keep the import audit and PYTHONPATH out of it.
    return {k: v for k, v in os.environ.items() if not k.startswith(("AMD_CI_AUDIT", "PYTHONPATH"))}


def run(cmd, log: Path, cwd=None, env=None, timeout=3600) -> int:
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {cmd}\n")
        f.flush()
        return subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    root = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / f"wait_bench_{args.state}"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    home = root / "home"
    log = root / "probe.log"
    obs: dict = {"state": args.state, "os": platform.platform(), "log": str(log)}
    env = clean_env()
    env.update(UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_SKIP_AUTOSTART="1")
    t0 = time.monotonic()
    if WIN:
        rc = run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "install.ps1", "--local", "--no-torch"],
                 log, cwd=args.checkout, env=env)
    else:
        rc = run(["bash", "install.sh", "--local", "--no-torch"], log, cwd=args.checkout, env=env)
    obs["install_rc"], obs["install_s"] = rc, round(time.monotonic() - t0)
    exe = next((p for p in [home / "bin" / "unsloth.exe", home / "bin" / "unsloth"] if p.exists()), None)
    if exe is None:
        exe = next(iter(sorted(home.rglob("unsloth.exe" if WIN else "unsloth"))), None)
    obs["unsloth_bin"] = str(exe)
    dist = Path(args.checkout) / "studio" / "frontend" / "dist" / "index.html"
    obs["frontend_built_from_checkout"] = dist.exists()
    if rc != 0 or exe is None:
        obs["error"] = "install failed"
        args.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
        return

    venv = root / "bench"
    run([sys.executable, "-m", "venv", str(venv)], log, env=env)
    py = venv / ("Scripts/python.exe" if WIN else "bin/python")
    run([str(py), "-m", "pip", "install", "-q", "playwright", "psutil"], log, env=env)
    browser = "msedge" if WIN else "chromium"
    if not WIN and run([str(py), "-m", "playwright", "install", "chromium"], log, env=env) != 0:
        run([str(py), "-m", "playwright", "install", "--with-deps", "chromium"], log, env=env)

    port = free_port()
    studio_log = open(root / "studio.log", "w", encoding="utf-8")
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    studio = subprocess.Popen([str(exe), "studio", "-p", str(port)], env=env, stdout=studio_log,
                              stderr=subprocess.STDOUT, **kw)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(base + "/api/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        else:
            obs["error"] = "studio never answered /api/health"
            return
        out_json = root / "bench.json"
        rc = run([str(py), str(HERE / "device_wait_bench.py"), "--url", base, "--home", str(home),
                  "--password", "AmdCi-24446-pass", "--browser", browser, "--dpr", "1", "--label", args.state,
                  "--out", str(out_json), "--reps", str(args.reps), "--only", CONFIGS], log, env=env, timeout=2400)
        obs["bench_rc"] = rc
        if rc != 0:
            obs["log_tail"] = log.read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
        rows = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else []
        per: dict = {}
        for r in rows:
            c = per.setdefault(r["config"]["name"], {"wait_cpu": [], "idle_cpu": [], "static": [], "waiting": [], "errors": []})
            if r.get("error"):
                c["errors"].append(r["error"])
                continue
            c["wait_cpu"].append(r["wait"]["cpu_pct"])
            c["idle_cpu"].append(r["idle"]["cpu_pct"])
            c["static"].append(bool(r["wait_state"].get("static")))
            c["waiting"].append(bool(r["wait_state"].get("waiting")))
        for c in per.values():
            c["wait_cpu_median"] = statistics.median(c["wait_cpu"]) if c["wait_cpu"] else None
            c["idle_cpu_median"] = statistics.median(c["idle_cpu"]) if c["idle_cpu"] else None
        obs["configs"] = per
        if rows:
            obs["ua"] = rows[0].get("wait_state", {}).get("ua")
    finally:
        try:
            if WIN:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(studio.pid)], capture_output=True)
            else:
                os.killpg(studio.pid, 15)
        except Exception:  # noqa: BLE001
            pass
        studio_log.close()
        args.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
