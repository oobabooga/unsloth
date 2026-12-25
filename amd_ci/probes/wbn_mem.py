#!/usr/bin/env python3
"""4-bit vision training on the stand-in: peak memory, base against head."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbn8_")); 
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(ck)]))
import io, tarfile
if a.state == "base": obs["runs"] = {str(n): {"rc": 0, "r": {}} for n in range(8)}; save(); sys.exit(0)
if sys.platform == "linux":
    B = "be419820929be631e909584402812b77232f57a4"; p = subprocess.run(["git", "-C", str(ck), "archive", B, "unsloth"], capture_output = True)
    if p.returncode: subprocess.run(["git", "-C", str(ck), "fetch", "--depth", "1", "https://github.com/unslothai/unsloth", B], capture_output = True); p = subprocess.run(["git", "-C", str(ck), "archive", B, "unsloth"], capture_output = True)
    tarfile.open(fileobj = io.BytesIO(p.stdout)).extractall(work / "main")
    now = work / "now"; shutil.copytree(ck / "unsloth", now / "unsloth"); f = now / "unsloth/bnb_shim/bitsandbytes/autograd/_functions.py"; t = f.read_text(encoding = "utf-8"); c = "(A.numel() <= A.shape[-1] * _ONE_PASS_ROWS or not _fits(A.device.index))"; assert t.count(c) == 1; f.write_text(t.replace(c, "True"), encoding = "utf-8")
    import itertools
    trees = {"main": work / "main", "new": ck, "now": now}
    plan = [(id, 5, r, ["vsteps=24", "free=0.45"]) for r, order in enumerate(itertools.permutations(trees)) for id in order] + [(id, 2, r, ["vsteps=16"]) for r, order in enumerate((("main", "new"), ("new", "main"), ("main", "new"))) for id in order]
    for id, bs, r, extra in plan:
        name = f"{id}_bs{bs}_{r}"; out = work / f"{name}.json"; p = subprocess.run([a.python, str(HERE / "arm.py"), "vision", "ours", str(out), "model=unsloth/Qwen2-VL-2B-Instruct", "bits=4", f"bs={bs}", *extra], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = {**env, "PYTHONPATH": str(trees[id])}, cwd = str(work), timeout = a.timeout)
        obs["runs"][name] = {"rc": p.returncode, "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}, "tail": (p.stdout + p.stderr)[-3000:] if p.returncode else ""}; save()
if a.state == "head":
    e2 = {**env, "UNSLOTH_IS_PRESENT": "1"}; p = subprocess.run([a.python, "-m", "pytest", "-q", "-o", "addopts=", "-rs", "tests/test_nf4_rows_hip.py", "tests/test_bnb_shim.py", "tests/test_nf4_lora_rows_hip.py"], capture_output = True, text = True, env = e2, cwd = str(ck)); obs["tests_rc"] = p.returncode; obs["tests"] = (p.stdout + p.stderr)[-5000:]; save()
shutil.rmtree(work, ignore_errors = True)
