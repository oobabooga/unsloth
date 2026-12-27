import argparse
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument("--state", required=True)
p.add_argument("--checkout", required=True, type=Path)
p.add_argument("--out", required=True, type=Path)
a = p.parse_args()
backend = a.checkout.resolve() / "studio/backend"
sys.path.insert(0, str(backend))
from utils.hardware import hardware as hw

assert Path(hw.__file__).resolve().is_relative_to(backend)
out = {"os": platform.system(), "state": a.state}
initial = hw._npu_luid_at
if platform.system() == "Windows":
    from utils.hardware.npu import detect_amd_npu
    out["supported"] = detect_amd_npu()["supported"]
    real = hw._rocm_windows_counter_stdout_uncached
    def observe(cmd):
        if cmd == hw._NPU_LUID_PS:
            out["live_probe"] = True
        return real(cmd)
    hw._rocm_windows_counter_stdout_uncached = observe
    hw.time = SimpleNamespace(monotonic=lambda: 5.0)
    out["live_load"] = hw.npu_load_percent()
    out["live_luid"] = hw._npu_luid is not None

hw.platform = SimpleNamespace(system=lambda: "Windows")
hw._npu_hardware = {"supported": True}
hw.time = SimpleNamespace(monotonic=lambda: now)
hw._rocm_windows_adapter_engine_samples = lambda luid: None
def counter(cmd):
    if cmd == hw._NPU_LUID_PS:
        calls.append(now)
        return None if case == "missing" else "107977"
    if case == "retry" and now == 15:
        return None
    return "pid_10_luid_0x00000000_0x0001a5c9_phys_0_eng_0_engtype_Compute|42"

hw._rocm_windows_counter_stdout_uncached = counter
for case, times in {"boot":[5], "retry":[5, 15, 25], "late":[1000,1001,1020], "missing":[5,15,62,65]}.items():
    hw._npu_luid_at, hw._npu_luid, hw._npu_load_cache = initial, None, None
    calls, readings = [], []
    for now in times:
        readings.append(hw.npu_load_percent())
    out[case] = [calls, readings]
a.out.write_text(json.dumps(out), encoding="utf-8")
