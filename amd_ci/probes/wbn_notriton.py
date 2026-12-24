#!/usr/bin/env python3
"""4-bit vision training on the stand-in: peak memory, base against head."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbn8_")); 
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(ck)]))
M = "model=unsloth/Qwen3-0.6B"; R = obs["runs"]
sub = lambda cmd, e = env, cwd = work: subprocess.run([a.python, *map(str, cmd)], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = e, cwd = str(cwd), timeout = a.timeout)
if a.state == "head":  # the zoo change comes as one file over a copy of the installed package
    src = Path(sub(["-c", "import importlib.util as u; print(u.find_spec('unsloth_zoo').submodule_search_locations[0])"]).stdout.strip().splitlines()[-1])
    shutil.copytree(src, work / "z" / "unsloth_zoo"); shutil.copy(HERE / "new/fused_linear.py.txt", work / "z/unsloth_zoo/fused_losses/fused_linear.py")
    env["PYTHONPATH"] = os.pathsep.join([str(ck), str(work / "z")])
    obs["zoo_diff"] = subprocess.run(["diff", str(src / "fused_losses/fused_linear.py"), str(work / "z/unsloth_zoo/fused_losses/fused_linear.py")], capture_output = True, text = True).stdout[:4000]
shutil.copy(HERE / "new/adam_many.py.txt", work / "adam_many.py")
p = sub(["adam_many.py", ck, "cuda"], {**env, "UNSLOTH_BNB_SHIM_TRITON": "0"}); obs["adam"] = {"rc": p.returncode, "out": p.stdout[-6000:], "err": p.stderr[-1500:]}; save()
if a.state == "head":
    t = work / "tests"; t.mkdir(); shutil.copy(HERE / "new/zoo_test_fused_linear.py.txt", t / "test_fused_linear.py")
    e = {**env, "UNSLOTH_IS_PRESENT": "1"}
    p = sub(["-m", "pytest", "-q", "-o", "addopts=", "tests/test_fused_linear.py"], e); obs["zoo_tests"] = p.stdout[-2500:] + p.stderr[-500:]; save()
    p = sub(["-m", "pytest", "-q", "-o", "addopts=", "tests/test_bnb_shim.py", "tests/test_bnb_shim_adam8bit_gpu.py", "tests/test_bnb_shim_lion_ademamix_gpu.py"], cwd = ck); obs["core_tests"] = p.stdout[-2500:] + p.stderr[-500:]; save()
for rep in ("a", "b"):
  for name, args in (("t4", ["bits=4"]), ("n4", ["bits=4", "refuse=1"]), ("n16", ["bits=16", "refuse=1"])):
    if rep == "b" and name == "t4": continue
    out = work / f"{name}{rep}.json"; p = sub([HERE / "arm.py", "sft", "ours", out, M, "steps=12", "save=0", *(["prof=1"] if rep == "b" else []), *args])
    R[name + rep] = {"rc": p.returncode, "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}, "tail": (p.stdout + p.stderr)[-3000:] if p.returncode else ""}; save()
shutil.rmtree(work, ignore_errors = True)
