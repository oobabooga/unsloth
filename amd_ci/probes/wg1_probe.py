#!/usr/bin/env python3
"""WG1 probe (diagnostic): why do Muon distributed_ns gloo split tests differ bitwise on Windows? Observes only.
Per state: wg1_bmm.py (batch / thread invariance), wg1_trace.py (per Newton-Schulz call hashes per rank and phase),
and tests/test_muon_ddp_ns_gloo.py under env variants. JSON to --out."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--k", default = "matches_single_process or observer or subgroups or two_groups or no_grad")
a, _ = ap.parse_known_args()
ck = str(Path(a.checkout).resolve())
work = Path(tempfile.mkdtemp(prefix = f"wg1_{a.state}_"))
obs = {"state": a.state, "checkout": ck, "os": os.name}


def save():
    a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")


def run(cmd, extra = None, timeout = 1500):
    e = dict(os.environ, PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8", CUDA_VISIBLE_DEVICES = "", HIP_VISIBLE_DEVICES = "")
    e.pop("PYTEST_ADDOPTS", None)
    e.update(extra or {})
    try:
        p = subprocess.run(cmd, cwd = ck, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           env = e, timeout = timeout)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired as ex:
        return "timeout", str(ex)


py = sys.executable
rc, txt = run([py, "-c", "import pytest"])
if rc != 0:
    obs["pip_pytest"] = run([py, "-m", "pip", "install", "-q", "pytest"])[0]
save()
f = work / "bmm.json"
rc, txt = run([py, str(HERE / "wg1_bmm.py"), ck, str(f)])
obs["bmm"] = json.loads(f.read_text(encoding = "utf-8")) if f.exists() else {"rc": rc, "tail": txt[-3000:]}
save()
obs["trace"] = {}
for mode, sb in (("replicated", "9216"), ("replicated", "None"), ("observer", "9216")):
    for env_name, extra in (("default", {}), ("omp1", {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})):
        f = work / f"trace_{mode}_{sb}_{env_name}.json"
        rc, txt = run([py, str(HERE / "wg1_trace.py"), ck, str(f), mode, sb, "2"], extra)
        if f.exists():
            d = json.loads(f.read_text(encoding = "utf-8"))
            if env_name != "default":
                d.pop("log", None)
            obs["trace"][f"{mode}_{sb}_{env_name}"] = d
        else:
            obs["trace"][f"{mode}_{sb}_{env_name}"] = {"rc": rc, "tail": txt[-3000:]}
        save()
obs["tests"] = {}
for env_name, extra in (("default", {}), ("omp1", {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}),
                        ("cbwr", {"MKL_CBWR": "COMPATIBLE"}), ("cbwr_strict", {"MKL_CBWR": "AUTO,STRICT"})):
    rc, txt = run([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", "--color=no", "-k", a.k,
                   "tests/test_muon_ddp_ns_gloo.py"], extra)
    obs["tests"][env_name] = {"rc": rc, "summary": [l for l in txt.splitlines() if "passed" in l or "failed" in l][-3:],
                              "failed": [l for l in txt.splitlines() if l.startswith("FAILED")][:20]}
    save()
