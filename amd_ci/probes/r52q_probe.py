#!/usr/bin/env python3
"""INT8 attention on Radeon cards under Windows: do the other chips' kernels build here, does FLUX.3 klein run that path, and does the check at the load refuse a slow and a wrong kernel?"""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r52q"; p = argparse.ArgumentParser(); p.add_argument("--state", required=True); p.add_argument("--checkout", required=True); p.add_argument("--out", required=True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True); R = {"state": a.state, "runs": {}}
def save(): out.write_text(json.dumps(R, indent=1), encoding="utf-8")
W = Path(os.environ.get("RUNNER_TEMP") or ".") / "r52q"; A = out.parent / "r52q"; B = str(Path(a.checkout).resolve() / "studio" / "backend")
def sh(cmd, env, minutes):
    try: q = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", encoding="utf-8", timeout=60 * minutes); return q.returncode, q.stdout
    except subprocess.TimeoutExpired as e: return "timeout", str(e.stdout)[-3000:]
def main():
    if a.state != "head": R.update(done=True, note="everything runs on the head"); save(); return
    shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); A.mkdir(exist_ok=True); sys.path.insert(0, str(H)); import hubpin
    hf = W / "hf"; env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; env.update(HF_ENDPOINT=hubpin.start(), HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HOME=str(hf), HF_HUB_CACHE=str(hf / "hub"), HF_XET_CACHE=str(hf / "xet"), HF_ASSETS_CACHE=str(hf / "assets"), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    R["free_gb"] = round(shutil.disk_usage(W).free / 1e9); rc, t = sh([sys.executable, "-u", str(H / "cross_build.py"), B], {**env, "UNSLOTH_STUDIO_HOME": str(W / "h_build")}, 15); R["build"] = {"rc": rc, "log": t[-6000:]}; print(t[-4000:], flush=True); save()
    if (H / "BUILD_ONLY").exists(): R.update(done=True, only="build"); save(); return
    for i, m in enumerate(("off", "on", "auto", "slow", "wrong", "on", "off")):
        f = A / f"{i}_{m}.json"; t0 = time.time(); rc, t = sh([sys.executable, "-u", str(H / "child.py"), B, str(f), m], {**env, "UNSLOTH_STUDIO_HOME": str(W / f"h{i}")}, 30); (A / f"{i}_{m}.log").write_text(t[-200000:], encoding="utf-8")
        R["runs"][f"{i}_{m}"] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"error": f"rc {rc}: {t[-1500:]}"}; print(f"{i}_{m} rc {rc} {time.time() - t0:.0f} s", t[-1800:] if not f.exists() else json.dumps(R["runs"][f"{i}_{m}"], default=str)[:1800], flush=True); save(); shutil.rmtree(W / f"h{i}", ignore_errors=True)
    R["done"] = True; save()
if __name__ == "__main__":
    try: main()
    finally: shutil.rmtree(W, ignore_errors=True)
