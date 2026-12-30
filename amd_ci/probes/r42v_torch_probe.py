#!/usr/bin/env python3
"""FastWan 2.2 5B GGUF in a real Studio with PyTorch: load, text clip, start-picture clip, renamed file. Head only."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
H = Path(__file__).resolve().parent / "r42v"; p = argparse.ArgumentParser()
for n in ("--state", "--out"): p.add_argument(n, required=True)
p.add_argument("--checkout"); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); r = {"state": a.state, "lines": [], "rc": None}
def save(): out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(r, indent=1), encoding="utf-8")
save()
if a.state == "head":
    work = Path(os.environ["AMD_CI_WORK"]) / "r42v"; work.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and k != "PYTHONPATH"}
    env.update(STUDIO_INSTALL_HOME=os.environ["UNSLOTH_STUDIO_HOME"], STUDIO_PYTHON=sys.executable, R42V_MODE="torch", HF_HOME=str(work / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONPATH=str(H), UNSLOTH_DISABLE_AUTO_UPDATES="1")
    q = subprocess.Popen([sys.executable, "-u", str(H / "job.py")], cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for l in q.stdout: r["lines"].append(l.rstrip()[:1500]); print(l, end="", flush=True); len(r["lines"]) % 10 or save()
    r["rc"] = q.wait(); f = work / "out/result_torch.json"; r["result"] = json.loads(f.read_text()) if f.exists() else None
    shutil.copytree(work / "out", out.parent / "r42v", dirs_exist_ok=True)
save()
