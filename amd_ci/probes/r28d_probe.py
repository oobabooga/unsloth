#!/usr/bin/env python3
"""MiniMax-H3 GGUF video beside a CPU-only PyTorch on gfx1151 (probes/r28d/vk.py). The base state runs both arms; head repeats its result."""
import argparse, json, os, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; p.add_argument("--mode", default="short"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); share = Path(os.environ.get("RUNNER_TEMP", "/tmp")).resolve() / "r28d"; share.mkdir(parents=True, exist_ok=True); keep = share / "result.json"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else json.dumps({"runs": [], "error": "base state left no result"})); sys.exit(0)
art = out.parent / "r28d"; env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; env.update(ACC="vulkan", BUDGET_MIN="185", W=str(share / "work"), ART=str(art), PYTHONUTF8="1")
rc = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parent / "r28d/vk.py"), a.mode], env=env).returncode
f = art / "r28d.json"; r = {"rc": rc, "runs": json.loads(f.read_text()) if f.exists() else []}; keep.write_text(json.dumps(r)); out.write_text(json.dumps(r))
