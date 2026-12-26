"""The compiled gpt-oss decode tests of the tree that is imported."""
import os, subprocess, sys
os.environ["UNSLOTH_IS_PRESENT"] = "1"
import unsloth_zoo; root = os.path.dirname(os.path.dirname(os.path.abspath(unsloth_zoo.__file__))); print("TREE", root)
p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "--tb=long", "-p", "no:cacheprovider", "tests/test_moe_routed.py", "-k", "compiled_decode"], cwd = root, env = dict(os.environ, PYTHONPATH = root + os.pathsep + os.environ.get("PYTHONPATH", "")), capture_output = True, text = True)
open(os.path.join(os.environ.get("TESTQ_OUT", "."), "five.txt"), "w").write(p.stdout + p.stderr); L = [l for l in p.stdout.splitlines() if l.startswith(("PASSED", "FAILED", "ERROR", "E  "))]; print("
".join(L[-60:])); print(p.stdout.splitlines()[-1:]); sys.exit(p.returncode)
