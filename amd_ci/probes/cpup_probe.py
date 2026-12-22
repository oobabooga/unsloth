#!/usr/bin/env python3
"""Runs cpup/bench.py (CPU only finetunes, own CPU torch venv) at head; base only imports. Observes, never judges."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--arms-file", default = "arms.txt")
    a = ap.parse_args()
    out = a.out.resolve()
    d = out.parent
    obs: dict = {"state": a.state, "checkout": str(Path(a.checkout).resolve())}
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_PRELOAD")}
    venv = d / "cpuvenv"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if a.state == "head":
        logf = d / "bench.log"
        with open(logf, "ab") as fh:
            run = lambda c, **k: subprocess.run(c, stdout = fh, stderr = subprocess.STDOUT, env = env, **k).returncode
            fh.write(f"python {a.python}\n".encode()); fh.flush()
            obs["venv"] = [run([a.python, "-m", "venv", str(venv)])]
            if run([str(py), "-m", "pip", "--version"]):
                import urllib.request
                obs["venv"].append(run([a.python, "-m", "venv", "--clear", "--without-pip", str(venv)]))
                urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", d / "get-pip.py")
                obs["venv"].append(run([str(py), str(d / "get-pip.py")]))
            obs["venv"].append(run([str(py), "-m", "pip", "install", "-q", "torch==2.14.0", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"]))
            env.update(ARMS = (HERE / a.arms_file).read_text(encoding = "utf-8").strip(), BENCH_OUT = str(d), HF_HOME = str(d / "hf"))
            obs["rc"] = run([str(py), "-u", str(HERE / "bench.py")], timeout = 4 * 3600)
        obs["log"] = logf.read_text(encoding = "utf-8", errors = "replace")
        obs["results"] = [dict(json.loads(f.read_text(encoding = "utf-8")), name = f.stem) for f in sorted((d / "res").glob("*.json"))]
        for x in ("hf", "cpuvenv", "alt"):  # keep the artifact small
            import shutil
            shutil.rmtree(d / x, ignore_errors = True)
    out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
