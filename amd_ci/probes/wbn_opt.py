#!/usr/bin/env python3
"""Is the guard option off in a process that imports unsloth, and in one like Studio's image training, on a real Windows install?"""
import argparse, json, os, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1200)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); obs = {"state": a.state, "runs": []}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
END = """
import torch, sys
f = torch.compile(torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.GELU(), torch.nn.Linear(8, 8)).cuda()); y = f(torch.randn(4, 8, device = "cuda")).sum(); y.backward()
c = sys.modules["torch._dynamo.config"]; print("OUT", torch.__version__, "unsloth" in sys.modules, getattr(c, "use_recursive_dict_tags_for_guards", None), float(y) == float(y))
"""
CASES = {"unsloth": "import unsloth" + END, "studio": "from utils.subprocess_compat import survive_refused_windows_libraries as s; s()" + END, "plain": END}
for n in range(3):
    for name, code in CASES.items():
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ck), str(ck / "studio" / "backend")]), "PYTHONUTF8": "1"}
        p = subprocess.run([a.python, "-c", code], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(a.out.parent), timeout = a.timeout)
        obs["runs"].append({"case": name, "rc": p.returncode, "out": [l for l in p.stdout.splitlines() if l.startswith("OUT")], "tail": p.stderr[-1500:] if p.returncode else ""}); save()
if a.state == "head":
    p = subprocess.run([a.python, "-m", "pytest", "-q", "-o", "addopts=", "-rs", "tests/test_windows_clean_exit.py", "tests/test_windows_refused_libraries.py", "tests/test_nccl_default_env.py", "tests/test_cpu_allocator_env.py"], capture_output = True, text = True, env = {**os.environ, "UNSLOTH_IS_PRESENT": "1"}, cwd = str(ck)); obs["tests"] = (p.stdout + p.stderr)[-3000:]; save()
