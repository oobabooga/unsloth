#!/usr/bin/env python3
"""A card check that kills the process or raises: what does the next start do?"""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent / "markp"
p = argparse.ArgumentParser()
for n in ("state", "checkout", "out"): p.add_argument("--" + n, required=True)
a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True); R = {"state": a.state, "runs": {}}
def save(): out.write_text(json.dumps(R, indent=1), encoding="utf-8")
W = Path(os.environ.get("RUNNER_TEMP") or ".").resolve() / "markp"; B = str(Path(a.checkout).resolve() / "studio" / "backend")
PLAN = [("h1", "real"), ("h1", "real"), ("h2", "die"), ("h2", "real"), ("h2", "real"), ("h2", "real+expired"), ("h3", "raise"), ("h3", "real"), ("h4", "die+bare"), ("h4", "real+bare")]
def main():
    if a.state != "head": R.update(done=True, note="everything runs on the head"); save(); return
    shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True)
    for i, (home, how) in enumerate(PLAN):
        f = W / f"{i}.json"; env = dict(os.environ, UNSLOTH_STUDIO_HOME=str(W / home), PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        try: q = subprocess.run([sys.executable, "-u", str(H / "child.py"), B, str(f), how], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", encoding="utf-8", timeout=900); rc, t = q.returncode, q.stdout
        except subprocess.TimeoutExpired as e: rc, t = "timeout", str(e.stdout)
        r = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"error": t[-1500:]}
        R["runs"][f"{i}_{home}_{how}"] = dict(r, rc=rc); print(i, home, how, rc, json.dumps(r)[:1800], t[-600:] if "error" in r else "", flush=True); save()
    R["done"] = True; save()
try: main()
finally: shutil.rmtree(W, ignore_errors=True)
