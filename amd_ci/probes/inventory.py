import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch

p = argparse.ArgumentParser()
p.add_argument("--checkout", type=Path)
p.add_argument("--state")
p.add_argument("--out", type=Path)
a = p.parse_args()
root = (a.checkout / "studio/backend").resolve()
sys.path.insert(0, str(root))
from utils.hardware import nvidia

assert Path(nvidia.__file__).resolve().is_relative_to(root)
os_name = platform.system()
obs = {"system": os_name, "state": a.state}
with patch.object(nvidia, "_nvidia_smi_executable", return_value=sys.executable), patch.object(
    subprocess, "run", wraps=subprocess.run
) as run:
    results = [nvidia.get_physical_gpu_inventory() for _ in range(3)]
    visible = nvidia.get_backend_visible_gpu_info([0], "0")
    obs["launches"] = sum(c.args[0][0] == sys.executable and "--query-gpu=index,name,memory.total" in c.args[0] for c in run.call_args_list)
    obs["absent"] = [r["absent"] for r in results]
    obs["errors"] = [r["error"] for r in results]
    obs["visible"] = visible
with patch.object(nvidia.gpu_query, "run_nvidia_smi", return_value=subprocess.CompletedProcess([], 0, "0, NVIDIA A100, 81920\n")), patch.object(nvidia.platform, "system", return_value="Linux"):
    obs["control"] = nvidia.get_physical_gpu_inventory()["available"]
a.out.write_text(json.dumps(obs), encoding="utf-8")
