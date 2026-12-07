"""Per state: rotq_rows 4 vs 8 warps and the RDNA kernel probe time under the stock Triton and PyPI Triton 3.8.0 /
3.9.0 (pip --target dirs put first on PYTHONPATH), each Triton twice: a cold then a warm Triton cache. Observes only;
JSON to --out."""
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
ap.add_argument("--tritons", default = "stock,3.8.0,3.9.0")
a = ap.parse_args()
here = Path(__file__).resolve().parent
worker = here / "rw" / "worker.py"
backend = str(Path(a.checkout) / "studio" / "backend")
root = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir())
obs = {"state": a.state, "checkout": a.checkout, "runs": {}, "installs": {}}


def sh(cmd, env = None, timeout = 1800):
    try:
        p = subprocess.run(cmd, env = env, capture_output = True, text = True, encoding = "utf-8", errors = "replace",
                           timeout = timeout)
        return p.returncode, (p.stdout + p.stderr)[-3000:]
    except Exception as e:  # noqa: BLE001
        return None, repr(e)


for tv in a.tritons.split(","):
    env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_NATIVE_INT8_RDNA")}
    env.pop("CI", None)
    if tv != "stock":
        tdir = root / ("rw_triton_" + tv.replace(":", "_"))
        # "win:3.8.0.post29" = the triton-windows wheel of that release
        spec = f"triton-windows=={tv[4:]}" if tv.startswith("win:") else f"triton=={tv}"
        if not (tdir / "triton").is_dir():
            # --isolated and no PIP_* env: the job's constraints file pins the venv's own Triton
            penv = {k: v for k, v in os.environ.items() if not k.startswith("PIP_")}
            rc, tail = sh([a.python, "-m", "pip", "install", "--isolated", "-q", "--no-deps", "--target", str(tdir),
                           spec], env = penv)
            obs["installs"][tv] = {"rc": rc, "tail": tail[-800:]}
        env["PYTHONPATH"] = os.pathsep.join([str(tdir)] + [p for p in [env.get("PYTHONPATH")] if p])
    tag = tv.replace(":", "_")
    cache = tempfile.mkdtemp(prefix = f"rw_{a.state}_{tag}_", dir = str(root))
    env["TRITON_CACHE_DIR"] = cache
    for phase in ("cold", "warm"):
        out = a.out.parent / f"rw_{a.state}_{tag}_{phase}.json"
        rc, tail = sh([a.python, str(worker), "--backend", backend, "--out", str(out)], env = env, timeout = 2400)
        try:
            r = json.loads(out.read_text(encoding = "utf-8"))
        except Exception as e:  # noqa: BLE001
            r = {"read_error": repr(e)}
        r["rc"], r["tail"] = rc, tail[-1500:]
        obs["runs"][f"{tv}_{phase}"] = r
        a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
