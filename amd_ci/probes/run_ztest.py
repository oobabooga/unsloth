import json, os, subprocess, sys
p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ztest_fast_launch.py")], env = dict(os.environ, UNSLOTH_IS_PRESENT = "1"), capture_output = True, text = True)
print(p.stdout[-5000:]); json.dump({"ok": p.returncode == 0, "lines": [l[:300] for l in p.stdout.splitlines() if l.startswith(("PASSED", "FAILED", "SKIPPED", "ERROR"))]}, open(sys.argv[1], "w"), indent = 1); sys.exit(p.returncode)
