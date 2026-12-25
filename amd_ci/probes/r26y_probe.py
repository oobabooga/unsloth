#!/usr/bin/env python3
"""How long the INT8 attention check takes in a start after an update that edits other code: main's store against the branch's. Each side has its own copy of Studio, its own home and its own Triton cache."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "starts": []}; H = Path(__file__).resolve().parent / "r26y"; T0 = time.time()
if a.state == "head":
    be = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r26y"; tmp.mkdir(parents = True, exist_ok = True); trees = {}
    for side in ("main", "branch"):
        d = trees[side] = tmp / side / "studio"; shutil.copytree(be.parent, d, dirs_exist_ok = True, ignore = shutil.ignore_patterns("node_modules", "frontend", "tests", "__pycache__"))
        if side == "main":
            subprocess.run(["git", "apply", "-R", "-p1", str(H / "core.diff")], cwd = tmp / side, check = True, env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp)}); assert "code_digest" not in (d / "backend" / "core" / "inference" / "diffusion_probe_cache.py").read_text(encoding = "utf-8")
    inf = lambda side, f: trees[side] / "backend" / "core" / "inference" / f
    def edit(f, old, new):
        for side in trees:
            s = inf(side, f).read_text(encoding = "utf-8"); assert old in s, (side, f, old); inf(side, f).write_text(s.replace(old, new, 1), encoding = "utf-8")
    PLAN = [("new install", None), ("restart", None), ("other code 1", ("diffusion_int8_attention_dispatch.py", "LTX2_MIN_TOKENS = 8192", "LTX2_MIN_TOKENS = 8192  # one")), ("other code 2", ("diffusion_transformer_quant.py", "from __future__ import annotations", "# two\nfrom __future__ import annotations")), ("other code 3", ("diffusion_int8_attention.py", "def resolved_entry(", "def three():\n    return 3\n\n\ndef resolved_entry(")), ("other code 4", ("diffusion_attention.py", 'SDPA_FLASH = "flash"', 'SDPA_FLASH = "flash"\nSDPA_FOUR = "four"')), ("restart again", None), ("kernel line", ("diffusion_int8_attention_triton.py", "- 12582912.0", "- 12582912.0 + 0.0"))]
    for k, (what, change) in enumerate(PLAN):
        if change: edit(*change)
        for side in (("main", "branch") if k % 2 == 0 else ("branch", "main")):
            env = {**{x: y for x, y in os.environ.items() if "TOKEN" not in x and "API_KEY" not in x}, "UNSLOTH_STUDIO_HOME": str(tmp / side / "home"), "TRITON_CACHE_DIR": str(tmp / side / "triton"), "PYTHONPATH": str(trees[side] / "backend"), "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}; t = time.time()
            q = subprocess.run([sys.executable, "-W", "ignore", str(H / "start.py")], cwd = trees[side] / "backend", env = env, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 900)
            line = next((l[6:] for l in q.stdout.splitlines() if l.startswith("START ")), None); row = {"what": what, "side": side, **(json.loads(line) if line else {"error": (q.stdout + q.stderr)[-1500:]}), "process_s": round(time.time() - t, 1)}
            r["starts"].append(row); print(json.dumps(row), flush = True); out.write_text(json.dumps(r, indent = 1))
out.write_text(json.dumps(r, indent = 1)); print("done", round((time.time() - T0) / 60, 1), "min")
