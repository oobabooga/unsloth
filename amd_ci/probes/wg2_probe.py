#!/usr/bin/env python3
"""WG2 probe (diagnostic): why Muon FSDP2 owner row shards differ bitwise from one process on Windows CPU gloo.
Runs wg2_trace.py (per weight per step add records) and the fsdp2 owner test file. JSON to --out."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
a, _ = ap.parse_known_args()
ck = str(Path(a.checkout).resolve())
work = Path(tempfile.mkdtemp(prefix = f"wg2_{a.state}_"))
obs = {"state": a.state, "checkout": ck, "os": os.name}


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def run(cmd, extra = None, timeout = 1500):
    e = dict(os.environ, PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8", CUDA_VISIBLE_DEVICES = "", HIP_VISIBLE_DEVICES = "",
             UNSLOTH_IS_PRESENT = "1")
    e.pop("PYTEST_ADDOPTS", None)
    e.update(extra or {})
    try:
        p = subprocess.run(cmd, cwd = ck, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           env = e, timeout = timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as ex:
        return "timeout", str(ex)


py = sys.executable
if run([py, "-c", "import pytest"])[0] != 0:
    obs["pip_pytest"] = run([py, "-m", "pip", "install", "-q", "pytest"])[0]
obs["torch"] = run([py, "-c", "import torch; print(torch.__version__); print(torch.__config__.show())"])[1][-1500:]
save()
f = work / "adamw.json"
rc, txt = run([py, str(HERE / "wg2_adamw.py"), str(f)])
obs["adamw"] = json.loads(f.read_text(encoding = "utf-8")) if f.exists() else {"rc": rc, "tail": txt[-3000:]}
save()
for world in (2, 3, 4):
    f = work / f"trace{world}.json"
    rc, txt = run([py, str(HERE / "wg2_trace.py"), ck, str(f), str(world)])
    obs[f"trace{world}"] = json.loads(f.read_text(encoding = "utf-8")) if f.exists() else {"rc": rc, "tail": txt[-3000:]}
    save()
obs["skip_tests"] = True
save()
raise SystemExit(0)
rc, txt = run([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", "--color=no",
               "tests/test_muon_fsdp2_owner_gloo.py"])
obs["tests"] = {"rc": rc, "summary": [l for l in txt.splitlines() if "passed" in l or "failed" in l][-3:],
                "failed": [l for l in txt.splitlines() if l.startswith("FAILED")][:30]}
save()
