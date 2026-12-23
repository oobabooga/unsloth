#!/usr/bin/env python3
"""Probe: import and mapped-file costs of the first image / video load on Windows, CPU only, and the tests of the change."""
import argparse, json, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--out", required = True); p.add_argument("--checkout"); p.add_argument("--state"); a, _ = p.parse_known_args()
if a.state != "head": Path(a.out).write_text(json.dumps({"rc": 0, "skipped": True})); sys.exit(0)
d = Path(a.out).resolve().parent / "cold_p2"; B = Path(a.checkout) / "studio/backend"
def run(c, **k): return subprocess.run(c, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace", timeout = 2400, **k)
q = run([sys.executable, "-u", str(Path(__file__).with_name("cold_p2") / "probe2.py"), str(B), str(d)]); print(q.stdout[-60000:])
run([sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-asyncio"])
t = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *(f"tests/{x}.py" for x in ("test_mapped_release", "test_video_ltx25_te_own_partial", "test_lean_media_imports", "test_windows_encoder_place_first", "test_group_offload_background_pin", "test_hub_replay"))], cwd = B); print(t.stdout[-15000:])
Path(a.out).write_text(json.dumps({"rc": q.returncode, "done": "PROBE2_DONE" in q.stdout, "sum": [l for l in q.stdout.splitlines() if l.startswith("SUM ")] + t.stdout.splitlines()[-12:], "tail": q.stdout[-1500:]}, indent = 1), encoding = "utf-8")
