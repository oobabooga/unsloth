#!/usr/bin/env python3
"""One test, 20 runs in a process each: how often does it fail on this side?"""
import argparse, json, re, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state"); ap.add_argument("--checkout"); ap.add_argument("--out", type=Path); a, _ = ap.parse_known_args()
T = "tests/test_gallery_projects.py::test_concurrent_adds_of_one_item_all_succeed"; W = Path(a.checkout) / "studio/backend"; rows = []
for i in range(20):
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=line", "--color=no", "-p", "no:cacheprovider", T], cwd=W, capture_output=True, text=True, errors="replace")
    rows.append(dict(rc=p.returncode, failed=re.findall(r"^FAILED \S+?(\[[^\]]*\])", p.stdout, re.M), denied="WinError 5" in p.stdout, last=p.stdout.strip().splitlines()[-1:] )); print(rows[-1], flush=True)
a.out.write_text(json.dumps(dict(state=a.state, runs=len(rows), runs_with_a_failure=sum(r["rc"] == 1 for r in rows), strange=[r for r in rows if r["rc"] not in (0, 1)], rows=rows), indent=1))
