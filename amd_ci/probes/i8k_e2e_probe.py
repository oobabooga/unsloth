"""Per state: Studio end-to-end renders on this state's checkout, one fresh process (and Studio home) per arm, arms
from --arms (JSON list), in the listed order; an arm runs only in the states it names. Models download once per job
into a shared HF cache outside the uploaded out dir. Observes only; JSON to --out (rewritten after every arm)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--arms", required = True)
ap.add_argument("--arm-timeout", type = float, default = 5400)
a = ap.parse_args()
here = Path(__file__).resolve().parent
arms_file = Path(a.arms) if os.path.isabs(a.arms) else here / "i8k" / a.arms
arms = json.loads(arms_file.read_text(encoding = "utf-8"))
worker = here / "i8k" / "e2e_worker.py"
prompts = here / "i8k" / "prompts5.json"
backend = str(Path(a.checkout) / "studio" / "backend")
work = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())
a.out.parent.mkdir(parents = True, exist_ok = True)
hf = work / "i8k_hf"
hf.mkdir(parents = True, exist_ok = True)
obs = {"state": a.state, "checkout": a.checkout, "arms": {}, "order": [], "t0": time.time()}


def write():
    obs["elapsed_s"] = round(time.time() - obs["t0"], 1)
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")


for arm in arms:
    if a.state not in arm.get("states", ["base", "head"]):
        continue
    name = arm["name"]
    out = a.out.parent / f"e2e_{a.state}_{name}.json"
    img = a.out.parent / f"img_{a.state}_{name}"
    home = work / f"i8k_home_{a.state}_{name}"
    if home.exists():
        shutil.rmtree(home, ignore_errors = True)
    env = {k: v for k, v in os.environ.items()
           if k not in ("CI", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_HUB_TOKEN",
                        "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    env["HF_HOME"] = str(hf)
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["TRITON_CACHE_DIR"] = str(work / f"i8k_triton_{a.state}_{name}")
    env["TORCHINDUCTOR_CACHE_DIR"] = str(work / f"i8k_inductor_{a.state}_{name}")
    env.update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    cmd = [a.python, str(worker), "--backend", backend, "--model", arm["model"], "--quant", arm["quant"],
           "--steps", str(arm["steps"]), "--guidance", str(arm["guidance"]), "--prompts", str(prompts),
           "--n1", str(arm.get("n1", 5)), "--warm", str(arm.get("warm", 3)), "--warm-steps",
           str(arm.get("warm_steps", 3)), "--home", str(home), "--img-dir", str(img), "--out", str(out)]
    if arm.get("te"):
        cmd += ["--te", arm["te"]]
    if arm.get("n4"):
        cmd.append("--n4")
    t = time.time()
    try:
        with open(a.out.parent / f"e2e_{a.state}_{name}.log", "w", encoding = "utf-8") as logf:
            p = subprocess.run(cmd, env = env, stdout = logf, stderr = subprocess.STDOUT, timeout = a.arm_timeout)
        rc = p.returncode
    except Exception as e:  # noqa: BLE001
        rc = repr(e)
    try:
        r = json.loads(out.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        r = {"read_error": repr(e)}
    r["rc"], r["arm_wall_s"], r["arm"] = rc, round(time.time() - t, 1), arm
    obs["arms"][name] = r
    obs["order"].append(name)
    shutil.rmtree(home, ignore_errors = True)
    write()
obs["done"] = True
write()
