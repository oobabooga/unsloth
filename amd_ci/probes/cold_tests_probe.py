#!/usr/bin/env python3
"""Probe: the changed and new backend tests on Windows, one file at a time, with the stack of a test that hangs. Base runs the files it has."""
import argparse, json, re, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--out", required = True); p.add_argument("--checkout"); p.add_argument("--state"); a, _ = p.parse_known_args()
B = Path(a.checkout) / "studio/backend"; R = {}
FILES = ("test_group_offload_background_pin", "test_video_ltx25_te_own_partial", "test_diffusion_offload_prefetch", "test_diffusion_small_host_prefetch", "test_media_page_warm", "test_hub_replay", "test_lean_media_imports", "test_mapped_release",
         "test_windows_encoder_place_first", "test_video_ltx25_pin_beside_worker", "test_diffusion_compile_after_load")
if subprocess.run([sys.executable, "-c", "import pytest"]).returncode:
    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-asyncio"]).returncode: subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, "pytest", "pytest-asyncio"])
for x in FILES:
    if not (B / f"tests/{x}.py").exists(): R[x] = "not in this tree"; continue
    t = time.time(); log = Path(a.out).resolve().parent / f"{a.state}_{x}.txt"
    with open(log, "w", encoding = "utf-8") as f:
        q = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "pytest", "-v", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=60", f"tests/{x}.py"], cwd = B, stdout = f, stderr = subprocess.STDOUT)
        try: rc = q.wait(240)
        except subprocess.TimeoutExpired: subprocess.run(["taskkill", "/F", "/T", "/PID", str(q.pid)], capture_output = True); rc = "HUNG"
    s = log.read_text(encoding = "utf-8", errors = "replace"); m = re.findall(r"^=+ (.*(?:passed|failed|error|skipped).*) =+$", s, re.M)
    R[x] = f"rc {rc}, {time.time() - t:.0f} s, {m[-1] if m else 'no summary'}"; print("FILE", a.state, x, R[x], flush = True)
    if rc: print("\n".join(l[:300] for l in s.splitlines() if re.match(r"(FAILED|ERROR|E  )", l))[:6000], "\n--- tail\n", s[-5000:], flush = True)
Path(a.out).write_text(json.dumps({"rc": 0, "done": True, "sum": [f"{k}: {v}" for k, v in R.items()]}, indent = 1), encoding = "utf-8")
