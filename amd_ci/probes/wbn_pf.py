#!/usr/bin/env python3
"""test_import_unsloth_reuses_freed_buffers_on_windows on main and on the branch, four times each."""
import argparse, json, os, re, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1200)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); obs = {"state": a.state, "runs": []}
for n in range(8):
    p = subprocess.run([a.python, "-m", "pytest", "-q", "-o", "addopts=", "-rs", "tests/test_cpu_allocator_env.py", *(["tests/test_windows_clean_exit.py"] if a.state == "head" and n > 5 else ["-k", "reuses_freed"])], capture_output = True, text = True, env = {**os.environ, "UNSLOTH_IS_PRESENT": "1"}, cwd = str(ck)); t = p.stdout
    obs["runs"].append({"rc": 0, "pytest": p.returncode, "last": t.strip().splitlines()[-1:] , "why": re.findall(r"^E +AssertionError[^\n]*", t, re.M)}); a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
