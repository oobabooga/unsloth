#!/usr/bin/env python3
"""Probe: mapped file against plain reads (unmapbench.py, CPU), then the real upload on the card both ways (uploadbench.py) and the change's tests."""
import argparse, json, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--out", required = True); p.add_argument("--checkout"); p.add_argument("--state"); a, _ = p.parse_known_args()
D = Path(a.out).resolve().parent; H = Path(__file__).resolve().parent; rows = []; B = Path(a.checkout).resolve() / "studio/backend"
def go(cmd, cwd):
    r = subprocess.run([sys.executable, "-u", *map(str, cmd)], cwd = cwd, capture_output = True, text = True, errors = "replace", timeout = 1500)
    print(r.stdout[-12000:], r.stderr[-4000:], flush = True); return [l for l in r.stdout.splitlines() if l.startswith(("ROW", "cpus", "LOG", "FAILED", "ERROR")) or " passed" in l or " failed" in l]
if subprocess.run([sys.executable, "-c", "import pytest, pytest_asyncio"]).returncode: subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, "pytest", "pytest-asyncio"])
if a.state == "base": rows = go(["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_diffusion_fast_load.py", "tests/test_windows_rocm_igpu_cold_load.py", "tests/test_windows_checkpoint_unmap.py"], B)
else:
    rows = go(["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_mapped_file_read.py", "tests/test_diffusion_fast_load.py", "tests/test_windows_rocm_igpu_cold_load.py", "tests/test_windows_checkpoint_unmap.py", "tests/test_page_read_ahead.py"], B)
    rows += go([H / "uploadbench.py", B, D / "uploadbench.safetensors", "6"], D)
    rows += go([H / "coldbench.py", B, D / "coldbench.safetensors", "6"], D)
Path(a.out).write_text(json.dumps({"rc": 0, "done": True, "sum": rows}, indent = 1), encoding = "utf-8")
