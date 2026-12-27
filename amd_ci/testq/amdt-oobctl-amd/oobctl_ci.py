"""AMD CI, 8060S: does a read past the end of a block fault here at all? Without this, `0 faults` of the survey says nothing"""
import os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); G = []
for a in (["oobctl.py", "-1"], ["oobctl.py", "0"], ["oobctl.py", "4096"], ["oobmin.py"], ["oobmin.py", "377", "8", "4096"], ["oobmin.py", "377", "16", "4096"]):
    r = subprocess.run([sys.executable, "-u", H + "/" + a[0], *a[1:]], capture_output = True, text = True); print("CTL", a, "rc", r.returncode, "|".join(l[:170] for l in (r.stdout + r.stderr).splitlines() if "fault" in l.lower())[:400], flush = True)
