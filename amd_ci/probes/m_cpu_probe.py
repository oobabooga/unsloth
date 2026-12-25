#!/usr/bin/env python3
"""Probe: the always-on agent without a model: its tests, its prompt sizes, scripted days with every prompt kept."""
import argparse, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from agent_mem_probe import HERE, both_arms
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--days", default="4096:0,8192:0,8192:1,16384:0,32768:0,65536:0"); ap.add_argument("--distinct", default="0"); ap.add_argument("--nights", default="4096,8192,16384,32768"); ap.add_argument("--work", default="14"); ap.add_argument("--tests", default="claw")
a = ap.parse_args(); co = a.checkout.resolve(); setup = [both_arms(co, a.state)]; backend = co / "studio" / "backend"; out = a.out.resolve().parent / f"files_{a.state}"; out.mkdir(parents=True, exist_ok=True)
tmp = tempfile.mkdtemp(prefix="mcpu_"); lines, rcs = [], []
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-asyncio"], capture_output=True) if subprocess.run([sys.executable, "-c", "import pip"]).returncode == 0 else subprocess.run(["uv", "pip", "install", "-q", "--python", sys.executable, "pytest", "pytest-asyncio"], capture_output=True)
env = dict(os.environ, WORKSPACE=str(HERE), CLAW_TMP=tmp, HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers")
if a.tests == "none": env["M_DEBUG"] = "1"
if a.distinct == "1": env["M_DISTINCT"] = "1"
def run(name, cmd, cwd, extra={}):
    try: p = subprocess.run(cmd, cwd=cwd, env={**env, **extra}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=2400); text, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired as e: text, rc = str(e.stdout)[-4000:] + "\nTIMEOUT", 124
    (out / f"{name}.txt").write_text(text, encoding="utf-8"); return rc, text
def day(spec):
    ctx, fill, mode = (spec.split(":") + [""])[:3]; tag = f"{ctx}_{fill}{mode}"; d = f"{tmp}/dump_{tag}"; os.makedirs(d); rc, text = run(f"day_{tag}", [sys.executable, str(HERE / "battery.py"), "--backend", str(backend), "--tok", str(HERE / "tok"), "--ctx", ctx, "--fill", fill, "--work", a.work, "--dump", d, "--out", str(out / f"day_{tag}.json")], HERE, {"M_MODE": mode})
    rc2, pre = run(f"prefix_{tag}", [sys.executable, str(HERE / "m_prefix.py"), d], HERE)
    keep = [f"DAY {spec} " + x[:1100] for x in text.splitlines() if x.startswith(("SUMMARY", "STICKY", "Traceback")) and "terminal results" not in x]
    return rc, keep + [f"PREFIX {ctx}:{fill} " + x[:260] for x in pre.splitlines()]
def night(ctx):
    rc, text = run(f"night_{ctx}", [sys.executable, str(HERE / "battery.py"), "--backend", str(backend), "--tok", str(HERE / "tok"), "--ctx", ctx, "--night", "48", "--state", "8000"], HERE)
    return rc, [f"NIGHT {ctx} " + x[:500] for x in text.splitlines() if x.startswith("SUMMARY")] or [f"NIGHT {ctx} rc {rc} " + text[-400:].replace("\n", " | ")]
def test(name):
    rc, text = run(name, [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/" + name + ".py"], backend); return rc, ["TEST " + name + " " + x[:240] for x in text.splitlines() if " passed" in x or " failed" in x or x.startswith(("FAILED", "ERROR"))]
rc, text = (0, "") if a.tests == "none" else run("tools", [sys.executable, str(HERE / "m_tools.py"), str(backend)], HERE); lines += ["TOOLS " + x[:400] for x in text.splitlines()[-24:]]
names = [p.stem for w in a.tests.split(",") if w for p in sorted((backend / "tests").glob(f"test_*{w}*.py"))]
with ThreadPoolExecutor(int(os.environ.get("M_JOBS", "6"))) as pool:
    for rc, keep in [*pool.map(day, [x for x in a.days.split(",") if x])] + [*pool.map(night, [x for x in a.nights.split(",") if x])] + [*pool.map(test, names)]: rcs.append(rc); lines += keep
print("\n".join(lines)); a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rcs": rcs, "setup": setup + ["TREE " + str(backend)], "lines": lines, "runs": [dict(seed=0, when="cpu", key=str(i), ok=r == 0) for i, r in enumerate(rcs)]}, indent=1), encoding="utf-8")
