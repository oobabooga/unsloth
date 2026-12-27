"""The card tests named in TESTS, inside the tree under test."""
import os, subprocess, sys
root = next(p for p in [*os.environ.get("PYTHONPATH", "").split(os.pathsep), *sys.path, os.getcwd()] if p and os.path.isdir(os.path.join(p, "tests")) and (os.path.isdir(os.path.join(p, "unsloth")) or os.path.isdir(os.path.join(p, "unsloth_zoo"))))
print("ROOT", root, flush = True)
env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", PYTHONPATH = os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]))
p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rfE", "-o", "addopts=", "-p", "no:cacheprovider", *os.environ["TESTS"].split(",")], cwd = root, env = env, capture_output = True, text = True)
print(p.stdout[-6000:], p.stderr[-1500:], flush = True); sys.exit(p.returncode)
