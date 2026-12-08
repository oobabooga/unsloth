#!/usr/bin/env python3
"""G927-F1 probe: LoRA on the public Qwen3-0.6B-FP8 checkpoint (FP8Linear), 8 steps, this state's unsloth tree.
Observes only (JSON via --out): stage reached, losses, s/step, whether it timed out, the fp8 GEMM route taken."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--timeout", type = int, default = 1200)
ap.add_argument("--steps", type = int, default = 8)
a = ap.parse_args()
work = a.out.parent / f"fp8e2e_{a.state}"
work.mkdir(parents = True, exist_ok = True)
cell_out, log = work / "cell.json", work / "cell.log"
env = dict(os.environ)
env.update({"PYTHONFAULTHANDLER": "1", "PYTHONUTF8": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
            "UNSLOTH_COMPILE_LOCATION": str(work / "ucc"), "G927_MODELS": str(work / "models"), "G927_DUMP_EVERY": "300"})
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    env.pop(k, None)
cmd = [sys.executable, "-u", str(HERE / "g927_cell.py"), "--cell", "fp8_load_ckpt", "--out", str(cell_out),
       "--workdir", str(work), "--steps", str(a.steps)]
t = time.time()
with open(log, "w", encoding = "utf-8", errors = "replace") as fh:
    try:
        rc = subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env, timeout = a.timeout).returncode
        timed_out = False
    except subprocess.TimeoutExpired:
        rc, timed_out = "timeout", True
obs = {"state": a.state, "rc": rc, "timed_out": timed_out, "wall_s": round(time.time() - t, 1), "timeout_s": a.timeout}
if cell_out.is_file():
    try:
        obs["cell"] = json.loads(cell_out.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        obs["cell_error"] = repr(e)
text = log.read_text(encoding = "utf-8", errors = "replace")
obs["log_tail"] = text[-2000:]
a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
