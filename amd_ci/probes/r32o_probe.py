#!/usr/bin/env python3
"""Radeon 8060S: the Wan 2.2 5B video decoder, main's tree against the patched one, each arm in a process of its own. --plan names the steps."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r32o"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan", default = "a"); p.add_argument("--lim", type = float, default = 60)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r32o"; tmp.mkdir(parents = True, exist_ok = True); O = out.parent / "r32o"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout)); base = head.parent / "base"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", TRITON_CACHE_DIR = str(tmp / "triton"))
def run(name, cmd, limit):
    if (time.time() - T0) / 60 > a.lim: r["runs"].append({"name": name, "cut": True}); save(); return
    t = time.time(); f = O / f"{name}.log"; print("==", name, round((t - T0) / 60, 1), "min", flush = True)
    with open(f, "w", encoding = "utf-8") as w:
        try: rc = subprocess.run([sys.executable, *map(str, cmd)], env = env, stdout = w, stderr = subprocess.STDOUT, timeout = limit).returncode
        except subprocess.TimeoutExpired: rc = "time limit"
    s = f.read_text(encoding = "utf-8", errors = "replace"); L = s.splitlines(); x = {"name": name, "rc": rc, "s": round(time.time() - t, 1)}; r["runs"].append(x)
    if rc: x["error"] = s[-1200:]
    print(*[l[:700] for l in L if l.startswith(("RESULT", "SWEEP", "PROF", "sweep", "SMI"))][-90:], *(["ERROR rc", rc, *L[-25:]] if rc else []), sep = "\n", flush = True); save()
def dec(tree, name, *more): run(name, [H / "bench_decode.py", {"main": base, "patch": head}[tree], name, O / f"{name}.json", *more], 1500)
REF, SM = tmp / "ref.pt", tmp / "small.pt"; SMALL = ("--size", "30x52", "--frames", 5)
BEST = json.loads((H / "best.json").read_text()) if (H / "best.json").exists() else {}
try:
    import torch; r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0); r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1)
    from importlib.metadata import version; r["versions"] = {n: version(n) for n in ("diffusers", "triton")}; print(json.dumps(r), flush = True); assert (base / "studio").is_dir()
    run("fetch", ["-c", "import sys,os; sys.path.insert(0, sys.argv[1]); import hubpin; os.environ['HF_ENDPOINT']=hubpin.start(); from huggingface_hub import snapshot_download as s; print(s('Wan-AI/Wan2.2-TI2V-5B-Diffusers', allow_patterns=['vae/*']))", H], 2400); env["HF_HUB_OFFLINE"] = "1"
    if r["runs"][-1]["rc"]: raise RuntimeError("no model")
    if a.plan == "a":      # shared card: does it run, which settings
        dec("main", "small_ref", *SMALL, "--make-ref", SM); dec("main", "small_main", *SMALL, "--ref", SM); dec("patch", "small_patch", *SMALL, "--ref", SM); run("sweep", [H / "sweep.py", head, O / "sweep.json"], 1500); dec("patch", "prof_patch", "--prof", "--n", 3); dec("main", "prof_main", "--prof", "--n", 3)
    else:                  # exclusive card: the measurement
        dec("main", "ref", "--make-ref", REF); q = ("--ref", REF)
        for arm in BEST["order"]: dec(arm["tree"], arm["name"], *q, *arm.get("args", []))
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
