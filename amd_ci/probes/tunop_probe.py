"""Per state: two fresh processes on the per-arch gfx1151 (hip713) torch, Studio TunableOp default and with
UNSLOTH_DIFFUSION_ROCM_TUNABLEOP=0; observes crashes and output bytes. Observes only, JSON to --out."""
import argparse, json, os, subprocess, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True)
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--python", default=sys.executable)
a = ap.parse_args()
worker = Path(__file__).resolve().parent / "tunop" / "worker.py"
backend = str(Path(a.checkout) / "studio" / "backend")
obs = {"state": a.state, "arms": {}}
for arm, extra in (("default", {}), ("off", {"UNSLOTH_DIFFUSION_ROCM_TUNABLEOP": "0"})):
    out = a.out.parent / f"tunop_{a.state}_{arm}.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTORCH_TUNABLEOP_")}
    env.pop("UNSLOTH_DIFFUSION_ROCM_TUNABLEOP", None)
    env.update(extra)
    try:
        p = subprocess.run([a.python, str(worker), "--backend", backend, "--out", str(out)], env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1200)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-1500:]
    except Exception as e:  # noqa
        rc, tail = None, repr(e)
    try:
        r = json.loads(out.read_text(encoding="utf-8"))
    except Exception as e:  # noqa
        r = {"read_error": repr(e)}
    r["rc"], r["tail"] = rc, tail
    obs["arms"][arm] = r
obs["rc"] = 0
a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
