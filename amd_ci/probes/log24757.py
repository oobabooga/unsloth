import argparse
import os
from pathlib import Path
import shutil
import subprocess

p = argparse.ArgumentParser()
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
p.add_argument("--state")
a = p.parse_args()
exe = "node.exe" if os.name == "nt" else "node"
candidates = []
for env in ("RUNNER_TEMP", "GITHUB_WORKSPACE", "RUNNER_WORKSPACE"):
    if os.environ.get(env):
        candidates.extend(d / "externals/node24/bin" / exe for d in Path(os.environ[env]).parents)
if shutil.which(exe):
    candidates.append(Path(shutil.which(exe)))
for node in candidates:
    if node.is_file() and subprocess.run([node, "-e", "process.exit(typeof require('node:module').stripTypeScriptTypes === 'function' ? 0 : 1)"]).returncode == 0:
        print(node)
        subprocess.run([node, Path(__file__).with_suffix(".cjs"), a.checkout, a.out], check=True)
        break
else:
    raise RuntimeError("Runner Node with TypeScript support unavailable")
