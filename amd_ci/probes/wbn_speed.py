#!/usr/bin/env python3
"""Quiet timing on one gfx1151: bitsandbytes 0.51.0 against Unsloth's kernels, order real ours ours real, twice; and who is nearer to float32."""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}
def save(): a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
work = Path(tempfile.mkdtemp(prefix = "wbns_")); real = work / "real"
for c in ([a.python, "-m", "pip", "install", "-q"], ["uv", "pip", "install", "--python", a.python]):
    try: p = subprocess.run([*c, "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    except OSError as e: continue
    obs["real_install"] = [p.returncode, p.stderr[-300:]]
    if p.returncode == 0: break
env = dict(os.environ, PYTHONPATH = os.pathsep.join([str(ck), str(real)]), PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
def run(id, arm, kind, **extra):
    out = work / f"{id}.json"; p = subprocess.run([a.python, str(HERE / "wbn_speed_arm.py"), arm, kind, str(out)], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = {**env, **extra}, cwd = str(work))
    obs["runs"][id] = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {"rc": p.returncode, "tail": (p.stdout + p.stderr)[-2500:]}; save()
for i, arm in enumerate(("real", "ours", "ours", "real") * 2): run(f"train{i}_{arm}", arm, "train")
for i, arm in enumerate(("real", "ours", "ours", "real")): run(f"kern{i}_{arm}", arm, "kern")
for arm in ("real", "ours", "ref"): run(f"logits_{arm}", arm, "logits")
code = '''
import torch, json, sys
r, o, f = (torch.load(sys.argv[1] + f"/logits_{x}.json.pt") for x in ("real", "ours", "ref"))
d = lambda a, b: dict(mean = float((a - b).abs().mean()), max = float((a - b).abs().max()), rel = float((a - b).norm() / b.norm()), top1 = float((a.argmax(-1) == b.argmax(-1)).float().mean()))
print(json.dumps([dict(rows = len(f[i]), real_ours = d(o[i], r[i]), real_ref = d(r[i], f[i]), ours_ref = d(o[i], f[i])) for i in range(len(f))]))
'''
p = subprocess.run([a.python, "-c", code, str(work)], capture_output = True, text = True); obs["logits"] = json.loads(p.stdout) if p.returncode == 0 else p.stderr[-800:]; save()
