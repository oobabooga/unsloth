#!/usr/bin/env python3
"""The installer's own step that adds the kernel packs of a PC's other AMD cards, run for real on a Radeon 8060S that is told it has an RX 6950 XT beside it; and HSA_OVERRIDE_GFX_VERSION on Windows."""
import argparse, json, os, subprocess, sys, time, traceback
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); R = {"state": a.state, "steps": []}; save = lambda: out.write_text(json.dumps(R, indent = 1), encoding = "utf-8"); save()
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; env["PYTHONUTF8"] = "1"; tree = Path(os.path.abspath(a.checkout))
def py(name, code, **e):
    t = time.time(); q = subprocess.run([sys.executable, "-c", code], env = {**env, **e}, cwd = tree / "studio", capture_output = True, text = True, errors = "replace", timeout = 1500)
    x = {"name": name, "rc": q.returncode, "s": round(time.time() - t, 1), "out": q.stdout[-1800:] + " | " + q.stderr[-700:]}; R["steps"].append(x); print(json.dumps(x), flush = True); save(); return x
OP = "import torch, pathlib; print(torch.__version__, torch.cuda.get_device_properties(0).gcnArchName, sorted(f.name for f in (pathlib.Path(torch.__file__).parent / '.kpack').glob('*')), flush=True); print(torch.arange(10, device='cuda').sum().item(), (torch.ones(64,64,device='cuda') @ torch.ones(64,64,device='cuda')).sum().item())"
S = "import sys; sys.path.insert(0, '.'); import install_python_stack as s; real = s._windows_amd_adapter_names(); print('adapters', real, 'hipinfo', s._hipinfo_gfx_arches(), 'pick', s._detect_windows_gfx_arch());"
FAKE = S + "s._hipinfo_gfx_arches = lambda: []; s._windows_amd_adapter_names = lambda: [*real, 'AMD Radeon RX 6950 XT', 'AMD Radeon RX 7600M XT'];"
try:
    if a.state == "head":
        py("op", OP); py("op_hsa_own_pack", OP, HSA_OVERRIDE_GFX_VERSION = "10.3.0")
        py("real_pc_needs_nothing", S + "print('missing', s._other_windows_cards_without_packs('gfx1151'), 'pass', s._windows_rocm_device_packs_need_dependency_pass())")
        py("other_cards", FAKE + "print('missing', s._other_windows_cards_without_packs('gfx1151'), 'pass', s._windows_rocm_device_packs_need_dependency_pass()); s._ensure_rocm_torch(); print('after', s._other_windows_cards_without_packs('gfx1151'), 'pass', s._windows_rocm_device_packs_need_dependency_pass())")
        py("op_with_three_packs", OP)
        py("again", FAKE + "s.pip_install_try = lambda *x, **k: 1/0; s._ensure_rocm_torch(); print('nothing installed')")
        q = subprocess.run(["uv", "pip", "uninstall", "--python", sys.executable, "amd-torch-device-gfx1151", "rocm-sdk-device-gfx1151"], capture_output = True, text = True); print(q.stdout, q.stderr)
        py("op_other_packs", OP); py("op_other_packs_hsa", OP, HSA_OVERRIDE_GFX_VERSION = "10.3.0")
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-2500:]; print(R["error"], flush = True)
save()
