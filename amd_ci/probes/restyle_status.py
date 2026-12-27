import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--checkout",type=Path)
p.add_argument("--out",type=Path)
p.add_argument("--state")
a = p.parse_args()
studio = a.checkout.resolve() / "studio"
sys.path.insert(0, str(studio / "backend"))
from core.inference import video_restyle as vr
from core.inference.sd_cpp_engine import runtime_env

root = Path(os.environ["RUNNER_TEMP"]) / ("restyle-" + os.environ["GITHUB_RUN_ID"])
root.mkdir(exist_ok=True)
for name in (vr.MODEL_ENV, vr.VAE_ENV):
    f = root / (name + ".safetensors")
    f.touch()
    os.environ[name] = str(f)
obs = {"source": str(vr.__file__)}
for acc in ["cpu", "vulkan"]:
    target = root / acc
    exe = "sd-server.exe" if os.name == "nt" else "sd-server"
    if not list(target.rglob(exe)):
        subprocess.run([sys.executable, str(studio / "install_sd_cpp_prebuilt.py"), "--accelerator",
                        acc, "--install-dir", str(target)], check=True)
    binary = str(next(target.rglob(exe)))
    os.environ["SD_SERVER_PATH"] = binary
    devices = subprocess.run([binary, "--list-devices"], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", env=runtime_env(binary), timeout=60)
    status = vr.availability()
    obs[acc] = dict(rc=devices.returncode, listing=devices.stdout + devices.stderr,
                    ready=status["available"], reason=status["reason"], missing=status["missing"])
a.out.write_text(json.dumps(obs), encoding="utf-8")
