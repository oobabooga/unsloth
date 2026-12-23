#!/usr/bin/env python3
"""MiniMax-H3 GGUF with Speed Max on the native engine, Vulkan: main against main + the change (probes/sage/sage.py)."""
import argparse, json, os, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; a, _ = p.parse_known_args()
out = Path(a.out).resolve(); share = Path(os.environ.get("RUNNER_TEMP", "/tmp")).resolve() / "sage"; share.mkdir(parents=True, exist_ok=True); keep = share / "result.json"; H = Path(__file__).resolve().parent / "sage"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else json.dumps({"runs": []})); sys.exit(0)
art = out.parent / "sage"; env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; env.update(ACC="vulkan", BASE_SHA="2ea6ae7abc880f46b5d42608367617346c7950be", W=str(share / "work"), ART=str(art), PYTHONUTF8="1")
rc = subprocess.run([sys.executable, "-u", str(H / "sage.py"), "run"], env=env).returncode; f = art / "sage.jsonl"
r = json.dumps({"rc": rc, "runs": [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []}); keep.write_text(r); out.write_text(r)
