"""Windows with a card: removes the bitsandbytes package from this test environment and runs tests/test_windows_without_bitsandbytes.py of the tree."""
import importlib.util, os, subprocess, sys
root = os.path.dirname(os.path.dirname(importlib.util.find_spec("unsloth").origin)); t = os.path.join(root, "tests", "test_windows_without_bitsandbytes.py")
if not os.path.exists(t): print("NO SUCH FILE on main"); sys.exit(0)
pip = lambda *a: print(subprocess.run([sys.executable, "-m", "pip", *a], capture_output = True, text = True).stdout[-200:], flush = True)
pip("uninstall", "-y", "bitsandbytes"); pip("install", "-q", "pytest", "pytest-timeout")
rc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-o", "addopts=", "-p", "no:cacheprovider", t], cwd = root, env = {**os.environ, "PYTHONPATH": root}).returncode
pip("install", "--no-deps", "bitsandbytes==0.51.0"); print("PYTEST rc", rc); sys.exit(rc)
