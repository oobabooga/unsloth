#!/usr/bin/env python3
"""unsloth-zoo's fused loss tests on the card, with the changed file over a copy of the installed package."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1200)
a = ap.parse_args(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
if a.state == "head":
    work = Path(tempfile.mkdtemp(prefix = "wbnz_")); env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", PYTHONPATH = str(work / "z"))
    sub = lambda *cmd: subprocess.run([a.python, *cmd], capture_output = True, text = True, env = env, cwd = str(work), timeout = a.timeout)
    src = Path(sub("-c", "import importlib.util as u; print(u.find_spec('unsloth_zoo').submodule_search_locations[0])").stdout.strip().splitlines()[-1])
    shutil.copytree(src, work / "z/unsloth_zoo"); shutil.copy(HERE / "new/fused_linear.py.txt", work / "z/unsloth_zoo/fused_losses/fused_linear.py")
    (work / "tests").mkdir(); shutil.copy(HERE / "new/zoo_test_fused_linear.py.txt", work / "tests/test_fused_linear.py")
    obs["from"] = sub("-c", "import unsloth_zoo.fused_losses.fused_linear as f; print(f.__file__, f._TORCH_LOGITS)").stdout[-300:]
    p = sub("-m", "pytest", "-q", "-o", "addopts=", "-rf", "tests/test_fused_linear.py"); obs["tests"] = p.stdout[-2500:] + p.stderr[-500:]; save()
    p = sub("-m", "pytest", "-v", "-o", "addopts=", "tests/test_fused_linear.py", "-k", "few_logits"); obs["mine"] = p.stdout[-2500:]; save()
    shutil.copy(HERE / "new/diag.py.txt", work / "diag.py"); p = sub("diag.py"); obs["diag"] = p.stdout[-3000:] + p.stderr[-600:]; save()
    shutil.rmtree(work, ignore_errors = True)
