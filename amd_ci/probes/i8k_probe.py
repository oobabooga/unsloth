"""Per state: the gfx1151 W8A8 / bf16 microbench (probes/i8k/bench_worker.py) in fresh processes on this state's
checkout, main mode then TunableOp-tuned bf16, each with its own Triton cache. Observes only; JSON to --out."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--python", default = sys.executable)
ap.add_argument("--modes", default = "main,tunableop")
a = ap.parse_args()
here = Path(__file__).resolve().parent
worker = here / "i8k" / "bench_worker.py"
backend = str(Path(a.checkout) / "studio" / "backend")
obs = {"state": a.state, "checkout": a.checkout, "runs": {}}


def ensure_triton():
    try:
        p = subprocess.run([a.python, "-c", "import triton, triton.language; print(triton.__version__)"],
                           capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 300)
        obs["triton_check"] = (p.stdout + p.stderr)[-400:]
        if p.returncode == 0:
            return
        if sys.platform == "win32":
            q = subprocess.run([a.python, "-m", "pip", "install", "-q", "triton-windows==3.8.0.post29"],
                               capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 900)
            obs["triton_install"] = (q.stdout + q.stderr)[-800:]
    except Exception as e:  # noqa: BLE001
        obs["triton_check"] = repr(e)


ensure_triton()
for mode in a.modes.split(","):
    out = a.out.parent / f"i8k_{a.state}_{mode}.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTORCH_TUNABLEOP_")}
    env.pop("CI", None)  # torch's custom-op aliasing warning turns into an error under CI=true
    env["TRITON_CACHE_DIR"] = tempfile.mkdtemp(prefix = f"i8k_{a.state}_{mode}_")
    if mode == "tunableop":
        env.update({"PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "1",
                    "PYTORCH_TUNABLEOP_FILENAME": str(a.out.parent / f"i8k_tunableop_{a.state}%d.csv")})
    try:
        p = subprocess.run([a.python, str(worker), "--backend", backend, "--out", str(out), "--mode", mode],
                           env = env, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           timeout = 3000)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-3000:]
    except Exception as e:  # noqa: BLE001
        rc, tail = None, repr(e)
    try:
        r = json.loads(out.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        r = {"read_error": repr(e)}
    r["rc"], r["tail"] = rc, tail
    obs["runs"][mode] = r
a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
