#!/usr/bin/env python3
"""Drives amdv_flexkern.py: tile sizes and padding of the flex kernels on this card, and on newer ROCm builds of torch."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
tile = lambda m1, n1, m2, n2, w = 4, **k: {"bwd_BLOCK_M1": m1, "bwd_BLOCK_N1": n1, "bwd_BLOCK_M2": m2, "bwd_BLOCK_N2": n2,
                                            "bwd_num_stages": 1, "bwd_num_warps": w, **k}
ARMS = {"def": ({}, {}), "pad0": ({}, {"TORCHINDUCTOR_COMPREHENSIVE_PADDING": "0"}), "t32": (tile(32, 32, 32, 32), {}),
        "t16": (tile(16, 16, 16, 16), {}), "tmix": (tile(16, 32, 32, 16), {}), "t64w8": (tile(64, 64, 64, 64, 8), {}),
        "t32f64": (tile(32, 32, 32, 32, fwd_BLOCK_M = 64, fwd_BLOCK_N = 64, fwd_num_stages = 1, fwd_num_warps = 4), {})}
S4 = ["--heads", "8,4", "--batch", "2"]
S1 = ["--heads", "4,1", "--batch", "2"]
PLAN = {  # name -> (shape args, lengths, arms)
    "g4": (S4, "107,195,245,256,300,317,512,777,1024,2047", "def,pad0,t32,t16,tmix,t64w8,t32f64"),
    "g4b1": (["--heads", "8,4", "--batch", "1"], "245,300,1023", "def,t32"),
    "g4win": (S4 + ["--window", "128"], "300,777", "def,t32"),
    "g1": (S1, "245,300,1023,2047,4095", "def,t32,t16,t32f64"),
    "h16": (["--heads", "16,8", "--batch", "2"], "245,1023", "def,t32"),
    "h8k1": (["--heads", "8,1", "--batch", "2"], "245,1023", "def,t32"),
    "h8k8": (["--heads", "8,8", "--batch", "2"], "245,1023", "def,t32"),
    "d128": (["--heads", "32,16", "--head-dim", "128", "--batch", "2"], "245,1023", "def,t32"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = "head")
    ap.add_argument("--checkout", default = "")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--plan", default = ",".join(PLAN))
    ap.add_argument("--lens", default = "", help = "replace every length list")
    ap.add_argument("--arms", default = "", help = "replace every arm list")
    ap.add_argument("--torch", default = "", help = "extra torch builds: version@index,...")
    ap.add_argument("--torch-plan", default = "g4:def,pad0,t32:195,245,300,1023")
    a = ap.parse_args()
    out = a.out.resolve()
    obs = {"state": a.state, "runs": []}
    save = lambda: out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    save()
    if a.state != "head":
        return 0
    work = Path(os.environ.get("AMD_CI_WORK") or out.parent) / "kern"
    logs = out.parent / "runs"
    logs.mkdir(exist_ok = True)
    env0 = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "GITHUB_TOKEN") and
            not k.startswith(("AMD_CI_AUDIT", "UNSLOTH_"))}
    env0["PYTHONUTF8"] = "1"

    def arm(py, pre, name, shape, lens, armname):
        opts, env = ARMS[armname]
        todo, part = [x for x in lens.split(",") if x], 0
        while todo:
            tag = f"{pre}{name}_{armname}_{part}"
            c = work / tag
            c.mkdir(parents = True, exist_ok = True)
            js = logs / f"{tag}.json"
            e = dict(env0, TRITON_CACHE_DIR = str(c / "triton"), TORCHINDUCTOR_CACHE_DIR = str(c / "ind"), TMPDIR = str(c), TEMP = str(c), TMP = str(c), **env)
            t0 = time.time()
            with open(logs / f"{tag}.log", "wb") as fh:
                try:
                    rc = subprocess.run([py, "-u", str(HERE / "amdv_flexkern.py"), "--out", str(js), "--lens", ",".join(todo), "--opts",
                                         json.dumps(opts), *shape] + (["--code"] if part == 0 and armname in ("def", "t32") and name == "g4" else []),
                                        env = e, cwd = str(c), stdout = fh, stderr = subprocess.STDOUT, timeout = 1500).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            j = json.loads(js.read_text(encoding = "utf-8")) if js.is_file() else {"lens": {}}
            obs["runs"].append({"tag": tag, "arm": armname, "shape": name, "rc": rc, "wall_s": round(time.time() - t0, 1), **j})
            save()
            for L, r in j["lens"].items():
                print(tag, L, "rc", rc, {k: v for k, v in r.items() if k != "scratch"}, [(s["private"], s["vspill"]) for s in r.get("scratch", [])], flush = True)
            done = list(j["lens"])
            todo = todo[len(done):] if rc != 0 and done else []   # a crash ends the process: go on behind the length that died
            part += 1
            shutil.rmtree(c, ignore_errors = True)

    for name in a.plan.split(","):
        shape, lens, arms = PLAN[name]
        for x in (a.arms or arms).split(","):
            arm(a.python, "", name, shape, a.lens or lens, x)
    if a.torch:
        subprocess.run([a.python, "-m", "pip", "install", "-q", "--no-deps", "--target", str(work / "uv"), "uv==0.13.5"], check = True, env = env0)
        uv = str(work / "uv" / "bin" / "uv")
        for spec in a.torch.split(","):
            v, idx = spec.split("@")
            d = work / "venv"
            shutil.rmtree(d, ignore_errors = True)
            py = str(d / "bin" / "python")
            with open(logs / f"install_{v}.log", "wb") as fh:
                rcs = [subprocess.run(c, stdout = fh, stderr = subprocess.STDOUT, env = env0).returncode for c in (
                    [uv, "venv", "-q", "--python", a.python, str(d)],
                    [uv, "pip", "install", "--python", py, "--default-index", "https://pypi.org/simple", "--index", idx, f"torch=={v}", "numpy"])]
            print("install", v, rcs, flush = True)
            if any(rcs):
                obs["runs"].append({"tag": f"install_{v}", "rc": rcs, "lens": {}})
                save()
                continue
            name, arms, lens = a.torch_plan.split(":")
            for x in arms.split(","):
                arm(py, v.split("+")[1] + "_", name, PLAN[name][0], lens, x)
    shutil.rmtree(work, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
