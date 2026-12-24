#!/usr/bin/env python3
"""Runs the parts of plan.txt (one enc.py command per line) in new processes; each may name its own empty kernel cache (CACHE=name)."""
import argparse, json, os, re, subprocess, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r22o"; p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--plan", default = "plan.txt"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "steps": []}; tmp = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r22o"; tmp.mkdir(parents = True, exist_ok = True); LIM = 60 * float(os.environ.get("R22O_LIMIT_MIN", "120"))
if a.state == "head":
    for line in (HERE / a.plan).read_text().splitlines():
        if not line.strip() or line.startswith("#"): continue
        w = line.split(); env = dict(os.environ, R22O_BACKEND = str(Path(a.checkout).resolve() / "studio" / "backend"), PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HOME = str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
        while "=" in w[0]:
            k, v = w.pop(0).split("=", 1)
            if k == "CACHE": env.update(MIOPEN_USER_DB_PATH = str(tmp / v / "db"), MIOPEN_CUSTOM_CACHE_DIR = str(tmp / v / "bin")); [Path(env[q]).mkdir(parents = True, exist_ok = True) for q in ("MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR")]
            else: env[k] = v
        s = {"cmd": line, "rc": None, "lines": []}; r["steps"].append(s); t = time.time(); print(">>", line, flush = True); err = out.with_name(f"err_{len(r['steps']):02d}.log")
        try:
            q = subprocess.run([sys.executable, str(HERE / "enc.py"), w[0], str(tmp / "data"), *w[1:]], env = env, stdout = subprocess.PIPE, stderr = open(err, "wb"), timeout = max(30, LIM - (time.time() - T0))); s["rc"] = q.returncode; txt = q.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as e: s["rc"] = "timeout"; txt = (e.stdout or b"").decode("utf-8", "replace")
        s["lines"] = txt.splitlines()[-400:]; print(*s["lines"], sep = "\n", flush = True); s["s"] = round(time.time() - t, 1); e = err.read_text("utf-8", "replace").splitlines()
        if s["rc"]: s["err"] = [l[:300] for l in e if not l.startswith("@@") and "MIOpen" not in l][-25:]; print(*s["err"], sep = "\n", flush = True)
        cur = None; seen = {}   # which MIOpen solver each lowering took
        for l in e:
            if l.startswith("@@"): cur = l[3:]
            m = re.search(r"(?:Chosen Algorithm|chosen|Selected|solver|algorithm)[^:]*: *([\w:<>, ]*(?:Conv|Gemm|gemm)[\w<>, -]*)", l, re.I)
            if m and cur: seen.setdefault(cur, {}).setdefault(m.group(1).strip()[:80], 0); seen[cur][m.group(1).strip()[:80]] += 1
        if seen: s["solvers"] = seen; print(*[f"SOLVER {k}: {v}" for k, v in seen.items()], sep = "\n", flush = True)
        if err.stat().st_size > 3_000_000: err.write_bytes(err.read_bytes()[:3_000_000])
        out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
r["min"] = round((time.time() - T0) / 60, 1); out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); print("R22O_DONE", r["min"], "min", flush = True)
