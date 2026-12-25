#!/usr/bin/env python3
"""Does a restarted Studio find its stored text encoder check? Main and the branch, each its own copy and home, alternating real server starts, two loads and one picture per load."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--starts", default = "5"); p.add_argument("--repo-id", default = "black-forest-labs/FLUX.2-klein-4B")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); H = Path(__file__).resolve().parent / "r27a"; T0 = time.time(); r = {"state": a.state, "rows": []}
if a.state == "head":
    be = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; root = be.parent.parent; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r27a"; tmp.mkdir(parents = True, exist_ok = True); trees = {}
    for side in ("base", "head"):
        d = trees[side] = tmp / side; shutil.copytree(root / "studio", d / "studio", dirs_exist_ok = True, ignore = shutil.ignore_patterns("node_modules", "frontend", "tests", "__pycache__")); shutil.copytree(root / "unsloth", d / "unsloth", dirs_exist_ok = True, ignore = shutil.ignore_patterns("__pycache__"))
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-R", "-p1", "--ignore-whitespace", str(H / "core.diff")], cwd = trees["base"], check = True, env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp)})
    f = "studio/backend/core/inference/diffusion_te_truncate_cache.py"; assert "import marshal" in (trees["base"] / f).read_text(encoding = "utf-8") and "import marshal" not in (trees["head"] / f).read_text(encoding = "utf-8")
    hf = str(tmp / "hf"); mirror = os.environ.get("HUBPIN_MIRROR") or os.environ.get("HF_ENDPOINT") or ""
    e = {**{k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "PYTHONPATH"}, "HF_HOME": hf, "HF_HUB_CACHE": hf + "/hub", "HUBPIN_MIRROR": mirror, "HF_HUB_DISABLE_XET": "1", "PYTHONUTF8": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", a.repo_id, "--allow", "*.json", "*.txt", "*.jinja", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*", "scheduler/*", "--limit-min", "40"], env = e); r["fetch"] = [q.returncode, round(time.time() - T0)]
    if q.returncode == 0:
        w = out.parent / "starts"; e.update(R27A_BASE = str(trees["base"]), R27A_HEAD = str(trees["head"]), R27A_SPY = "1", R27A_GPU = "1", R27A_GEN = "1")
        q = subprocess.run([sys.executable, str(H / "starts.py"), a.starts, str(w), f"load1={a.repo_id}", f"load2={a.repo_id}"], env = e, cwd = tmp); r["starts_rc"] = q.returncode
        if (w / "rows.json").exists(): r["rows"] = json.loads((w / "rows.json").read_text())
        for h in w.glob("home_*"):
            s = h / "cache" / "diffusion_te_truncate.json"; s.exists() and shutil.copy(s, w / f"store_{h.name}.json"); shutil.rmtree(h, ignore_errors = True)
        subprocess.run([sys.executable, str(H / "dumps.py"), str(w)])
    out.write_text(json.dumps(r, indent = 1))
else: out.write_text(json.dumps(r))
print("done", round((time.time() - T0) / 60, 1), "min")
