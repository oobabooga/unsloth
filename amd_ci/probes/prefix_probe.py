#!/usr/bin/env python3
"""Probe: scripted chats through this checkout's real chat route; how much of each prompt was already in the prompt before it. No GPU, no weights. Observes only."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--grid", required=True, help="cells, comma separated, or a file next to this one"); ap.add_argument("--jobs", default="6"); ap.add_argument("--head-env", default=""); ap.add_argument("--base-diff", default="")
a = ap.parse_args()
TOK = dict(qwen35="unsloth/Qwen3.5-4B", gemma4="unsloth/gemma-4-E2B-it", llama3="unsloth/Llama-3.2-3B-Instruct", ministral3="unsloth/Ministral-3-3B-Instruct-2512", mistral32="unsloth/Mistral-Small-3.2-24B-Instruct-2506", gptoss="unsloth/gpt-oss-20b")
work = Path(os.environ.get("RUNNER_TEMP", a.out.resolve().parent)) / f"prefix_{a.state}"; shutil.rmtree(work, ignore_errors=True)
from huggingface_hub import hf_hub_download
for n, r in TOK.items():
    d = work / "temp/slimI/tok" / n; d.mkdir(parents=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"): shutil.copy(hf_hub_download(r, f), d / f)
out = work / "temp/slimI/out"; out.mkdir(parents=True)
grid = (HERE / a.grid).read_text().split() if (HERE / a.grid).exists() else a.grid.split(";")
env = dict(os.environ, WORKSPACE=str(work), UNSLOTH_STUDIO_HOME=str(work / "home"), PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
env.update(x.split("=", 1) for x in a.head_env.split(",") if x and a.state == "head")
if a.base_diff and a.state == "base": subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / a.base_diff)], cwd=a.checkout, check=True)
p = subprocess.run([sys.executable, str(HERE / "prefix_trace.py"), "--tree", str(a.checkout.resolve()), "--grid", " ".join(grid), "--jobs", a.jobs, "--out", "temp/slimI/out/"], env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
print(p.stdout[-6000:]); cells = {}; logs = {}
for f in sorted(out.glob("*.log")):
    j = f.with_suffix("") if False else Path(str(f)[:-4] + ".json")
    if j.exists(): d = json.loads(j.read_text(encoding="utf-8")); cells[f.stem] = dict(summary=d["summary"], rows=d["rows"], fits=d["fits"], err=d["err"])
    else: logs[f.stem] = f.read_text(errors="replace")[-3000:]; print("NO RESULT", f.stem, logs[f.stem][-1500:])
a.out.write_text(json.dumps({"state": a.state, "rc": p.returncode, "asked": len(grid), "cells": cells, "failed": logs}, indent=1), encoding="utf-8")
