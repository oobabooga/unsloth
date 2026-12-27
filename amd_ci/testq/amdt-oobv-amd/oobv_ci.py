"""AMD CI, 8060S: which 16-bit products of the matrix library read past the end of an input"""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]
if os.path.exists("/tmp/oobv_done_" + os.environ.get("GITHUB_RUN_ID", "x")): sys.exit(0)
open("/tmp/oobv_done_" + os.environ.get("GITHUB_RUN_ID", "x"), "w").close()
r = subprocess.run([sys.executable, "-u", H + "/oobv.py", O + "/oobv.json", "all"], stdout = open(O + "/oobv.log", "w"), stderr = subprocess.STDOUT); print("\n".join(l[:200] for l in open(O + "/oobv.log", errors = "replace").read().splitlines() if l.startswith(("FAULT", "OOBV", "CHILD"))), flush = True); sys.exit(r.returncode)
