"""run_pytest.py OUT TESTFILE[::name] ... [-k expr]: pytest inside the tree that is first on PYTHONPATH; summary lines to OUT."""
import json, os, subprocess, sys
out, args = os.path.abspath(sys.argv[1]), sys.argv[2:]
root = os.path.abspath(next(p for p in os.environ["PYTHONPATH"].split(os.pathsep) if os.path.isdir(os.path.join(p, "unsloth", "bnb_shim"))))
env = dict(os.environ, UNSLOTH_IS_PRESENT = "1", PYTHONPATH = os.pathsep.join(os.path.abspath(p) for p in os.environ["PYTHONPATH"].split(os.pathsep)))
p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-o", "addopts=", "-p", "no:cacheprovider", *args], cwd = root, env = env, capture_output = True, text = True)
print(p.stdout[-12000:]); print(p.stderr[-3000:])
L = [l[:400] for l in p.stdout.splitlines() if l.startswith(("PASSED", "FAILED", "ERROR", "SKIPPED"))]
json.dump({"root": root, "rc": p.returncode, "lines": L, "tail": p.stdout.splitlines()[-1:]}, open(out, "w"), indent = 1)
sys.exit(0 if p.returncode in (0, 1) and L else 2)   # failing tests are the observation; no result lines is a harness fault
