#!/usr/bin/env python3
"""Probe: what a large diff and a long tool-heavy chat cost in this state's own frontend, on the machine's own browser.

Builds the checkout's frontend, then runs diff_bench.py (a 4,800-line diff and a 40-file list) and panel_views.py
(a 200-turn chat streamed, typed in and scrolled beside each side panel view). Edge on Windows (WebView2's
engine), Chromium on Linux. Observes only; writes JSON to --out.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import threading
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIN = platform.system() == "Windows"
NODE = "v22.21.1"


def run(cmd, log: Path, cwd=None, env=None, timeout=3000) -> int:
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n$ {cmd}\n")
        f.flush()
        return subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout).returncode


def node_dir(root: Path) -> Path:
    name = f"node-{NODE}-win-x64" if WIN else f"node-{NODE}-linux-x64"
    if not (root / name).exists():
        archive = root / (name + (".zip" if WIN else ".tar.xz"))
        urllib.request.urlretrieve(f"https://nodejs.org/dist/{NODE}/{archive.name}", archive)
        if WIN:
            zipfile.ZipFile(archive).extractall(root)
        else:
            tarfile.open(archive).extractall(root, filter="data")
    return root / name


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(folder: Path) -> str:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--turns", type=int, default=200)
    ap.add_argument("--views", default="closed,Activity,Changes")
    args = ap.parse_args()
    temp = Path(os.environ.get("RUNNER_TEMP", "/tmp"))
    root = temp / f"ui_long_chat_{args.state}"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    log = root / "probe.log"
    obs: dict = {"state": args.state, "os": platform.platform(), "diff": {}, "panel": []}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AMD_CI_AUDIT", "PYTHONPATH"))}
    env["PYTHONUTF8"] = "1"
    try:
        node = node_dir(temp)
        bin_dir = node if WIN else node / "bin"
        env["PATH"] = f"{bin_dir}{os.pathsep}{env['PATH']}"
        npm = [bin_dir / "node.exe", node / "node_modules/npm/bin/npm-cli.js"] if WIN else [bin_dir / "node", node / "lib/node_modules/npm/bin/npm-cli.js"]
        frontend = Path(args.checkout).resolve() / "studio" / "frontend"
        vite = [npm[0], frontend / "node_modules/vite/bin/vite.js", "build"]
        obs["npm_rc"] = run([*npm, "ci", "--no-fund", "--no-audit", "--ignore-scripts"], log, cwd=frontend, env=env)
        app, page = root / "app", root / "page"
        obs["build_rc"] = run([*vite, "--outDir", app, "--emptyOutDir"], log, cwd=frontend, env=env)
        for item in (HERE / "diffpage").iterdir():
            shutil.copy(item, frontend / item.name)
        obs["page_rc"] = run([*vite, "--config", "vite.diffbench.config.ts"], log, cwd=frontend, env={**env, "DIFFBENCH_OUT": str(page)})
        for item in (HERE / "diffpage").iterdir():
            (frontend / item.name).unlink(missing_ok=True)
        venv = temp / "ui_long_chat_venv"
        py = venv / ("Scripts/python.exe" if WIN else "bin/python")
        if not py.exists():
            run([sys.executable, "-m", "venv", venv], log, env=env)
            run([py, "-m", "pip", "install", "-q", "playwright", "psutil"], log, env=env)
        if not WIN and run([py, "-m", "playwright", "install", "chromium"], log, env=env) != 0:
            run([py, "-m", "playwright", "install", "--with-deps", "chromium"], log, env=env)
        channel = ["channel=msedge"] if WIN else []
        url = serve(page) + "/smoke-diffbench.html"
        for name, query, dpr in (("file_4800", "mode=file&rows=4800", 1), ("file_4800_hidpi", "mode=file&rows=4800", 2), ("files_40_hidpi", "mode=panel&files=40", 2)):
            got = subprocess.run([str(py), str(HERE / "diff_bench.py"), f"{url}?{query}", name, f"dpr={dpr}", f"reps={args.reps}", f"shot={root / (name + '.png')}", *channel],
                                 env=env, capture_output=True, text=True, encoding="utf-8", timeout=1800)
            line = next((x for x in got.stdout.splitlines() if x.startswith("{")), None)
            obs["diff"][name] = json.loads(line) if line else {"error": (got.stdout + got.stderr)[-1500:]}
        out = root / "panel"
        rc = run([py, HERE / "panel_views.py", f"{args.state}={app}"], log, timeout=5400,
                 env={**env, "PB_REPO": str(Path(args.checkout).resolve()), "PB_OUT": str(out), "PB_TURNS": str(args.turns), "PB_REPS": str(args.reps), "PB_VIEWS": args.views, "PB_CHANNEL": "msedge" if WIN else ""})
        obs["panel_rc"] = rc
        if (out / "panel.json").exists():
            obs["panel"] = json.loads((out / "panel.json").read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        obs["error"] = f"{type(exc).__name__}: {exc}"[:600]
    finally:
        obs["log_tail"] = log.read_text(encoding="utf-8", errors="replace").splitlines()[-60:] if log.exists() else []
        args.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
