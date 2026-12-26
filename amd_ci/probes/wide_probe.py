#!/usr/bin/env python3
"""A third of the wide test files in one checkout: in parallel as Backend CI runs them, the files CI keeps apart one process each, then every failure once more alone."""
import argparse, json, os, re, shutil, subprocess, sys, time, xml.etree.ElementTree as ET
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--shard", type=int, required=True); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=5400)
a, _ = ap.parse_known_args(); T0 = time.time(); D = json.load(open(Path(__file__).with_name("wide_files.json"))); W = Path(a.checkout) / "studio/backend"; work = a.out.resolve().parent; py = sys.executable
for cmd in ([shutil.which("uv") or "uv", "pip", "install", "-q", "--python", py], [py, "-m", "pip", "install", "-q"]):
    try:
        if subprocess.run([*cmd, "pytest", "pytest-xdist", "pytest-timeout", "pytest-asyncio"]).returncode == 0: break
    except OSError: pass
have = [f for f in D["shards"][a.shard] if (W / "tests" / f).exists()]; absent = sorted(set(D["shards"][a.shard]) - set(have)); apart = [f for f in have if f in D["alone"]]; many = [f for f in have if f not in D["alone"]]
def run(name, targets, extra, limit):
    x = work / f"{a.state}_{name}.xml"; log = open(work / f"{a.state}_{name}.txt", "w", encoding="utf-8")
    try: rc = subprocess.run([py, "-m", "pytest", "-q", "--tb=short", "--color=no", "-p", "no:cacheprovider", "--timeout=330", "--timeout-method=thread", "-o", "asyncio_default_fixture_loop_scope=function", f"--junitxml={x}", "-o", "junit_family=xunit1", *extra, *targets], cwd=W, stdout=log, stderr=subprocess.STDOUT, timeout=limit, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)).returncode
    except subprocess.TimeoutExpired: rc = "time"
    log.close(); got = {}
    if x.exists():
        for c in ET.parse(x).getroot().iter("testcase"):
            f = c.get("file") or c.get("classname", "").replace(".", "/") + ".py"; f = re.sub(r"^.*?(tests/)", r"\1", f.replace("\\", "/")); cls = (c.get("classname") or "").split(".")[-1]; i = f"{f}::" + (f"{cls}::" if cls[:1].isupper() else "") + c.get("name", "")
            got[i] = "failed" if c.find("failure") is not None else "error" if c.find("error") is not None else "skipped" if c.find("skipped") is not None else "passed"
    return rc, got
rcs, R = {}, {}
rc, got = run("many", [f"tests/{f}" for f in many], ["-n", str(a.workers), "--dist", "loadgroup", "--max-worker-restart=8"], a.limit); rcs["many"] = rc; R.update(got)
for f in apart: rc, got = run("apart_" + f[:-3], [f"tests/{f}"], [], 1500); rcs[f] = rc; R.update(got)
bad = sorted(i for i, v in R.items() if v in ("failed", "error")); again = {}
for f in dict.fromkeys(i.split("::")[0] for i in bad):
    ids = [i for i in bad if i.startswith(f + "::")]; rc, got = run("again_" + Path(f).stem, [f] if len(ids) > 40 or any("::" not in i or i.endswith("::") for i in ids) else ids, [], 900); again.update({i: got.get(i, "no result") for i in ids})
files = {i.split("::")[0].split("/")[-1] for i in R}; n = lambda v: sum(x == v for x in R.values())
obs = dict(state=a.state, shard=a.shard, files=len(have), absent=absent, files_with_results=len(files & set(have)), files_without=sorted(set(have) - files), rcs=rcs, passed=n("passed"), failed=n("failed"), errors=n("error"), skipped=n("skipped"), bad=bad, again=again, secs=round(time.time() - T0))
a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8"); print(json.dumps({k: v for k, v in obs.items() if k not in ("bad", "again")})[:3000]); print("still bad alone", [i for i, v in again.items() if v != "passed"][:80])
