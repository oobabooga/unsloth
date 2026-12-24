#!/usr/bin/env python3
"""Qwen-Image GGUF with a LoRA on the sd.cpp Vulkan build on gfx1151 (probes/qlora/qlora.py). The base state runs everything; head repeats its result."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; a, _ = p.parse_known_args()
out = Path(a.out).resolve(); share = Path(os.environ.get("RUNNER_TEMP", "/tmp")).resolve() / "qlora"; share.mkdir(parents=True, exist_ok=True); keep = share / "result.json"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else json.dumps({"runs": []})); sys.exit(0)
here = Path(__file__).resolve().parent / "qlora"; art = out.parent / "qlora"
env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; env.update(json.loads((here / "config.json").read_text()), W=str(share / "work"), ART=str(art), PYTHONUTF8="1")
rc = subprocess.run([sys.executable, "-u", str(here / "qlora.py")], env=env).returncode; f = art / "results.json"
keep.write_text(json.dumps({"rc": rc, "runs": json.loads(f.read_text(encoding="utf-8")) if f.exists() else []})); out.write_text(keep.read_text()); shutil.rmtree(share / "work", ignore_errors=True)
