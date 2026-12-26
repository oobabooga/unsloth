#!/usr/bin/env python3
"""Probe: a person's day in the terminal interface against llama-server with thinking on; old binary (base) and new binary (head)."""
import argparse, glob, gzip, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
def server_binary():
    for root in [os.environ.get("LLAMA_ROOT"), os.environ.get("UNSLOTH_STUDIO_HOME"), os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))), os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")]:
        for p in sorted(glob.glob(os.path.join(root or "/none", "**", "llama-server"), recursive=True)):
            if os.access(p, os.X_OK): return p
    raise SystemExit("FATAL no llama-server found")
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout"); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--model", default="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL/*.gguf"); ap.add_argument("--ctx", default="16384")
a = ap.parse_args(); a.out = a.out.resolve(); a.out.parent.mkdir(parents=True, exist_ok=True); rows, setup, rc = [], [], 0
try:
    try: import pyte, wcwidth, PIL  # noqa: F401
    except ImportError:
        t = str(a.out.parent.parent / f"py_{a.state}"); r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", t, "pyte", "wcwidth", "pillow"], capture_output=True, text=True)
        if r.returncode: r = subprocess.run(["uv", "pip", "install", "-q", "--target", t, "--python", sys.executable, "pyte", "wcwidth", "pillow"], capture_output=True, text=True)
        setup.append("PIP " + (r.stderr or "")[-300:]); sys.path.insert(0, t)
    work = Path(os.environ.get("AMD_CI_WORK", a.out.parent)); binary = work / f"mimir_{a.state}"; binary.write_bytes(gzip.open(HERE / f"mimir_{a.state}.gz").read()); binary.chmod(0o755)
    os.environ.setdefault("HF_HOME", str(work / "hf")); from huggingface_hub import snapshot_download
    repo, f = a.model.split(":"); model = sorted(glob.glob(os.path.join(snapshot_download(repo, allow_patterns=[f]), f)))[0]; setup.append(f"SERVER {server_binary()} MODEL {model}")
    import real; rows = real.day(str(binary), server_binary(), model, str(a.out.parent / f"screens_{a.state}"), int(a.ctx), ["-ngl", "99", "--no-context-shift", "--temp", "0.6", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"])
except BaseException as e:
    rc = 1; setup.append("FATAL " + repr(e)[:300] + traceback.format_exc()[-900:])
a.out.write_text(json.dumps(dict(state=a.state, rc=rc, setup=setup, rows=rows), indent=1)); print(setup, flush=True)
