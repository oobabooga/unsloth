#!/usr/bin/env python3
"""Real ROCm torch + the shipped Vulkan llama.cpp build: does the APU keep its shared-memory answer?"""
import argparse, json, subprocess, sys, tarfile, tempfile, urllib.request, zipfile
from pathlib import Path

TAG = "b13171-mix-036ab38"
CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from core.inference.llama_cpp import LlamaCppBackend as B
b = sys.argv[2]
B._find_llama_server_binary = staticmethod(lambda *a, **k: b)
o = {"vulkan_build": B._is_vulkan_backend(None), "rocm_apus": sorted(B._rocm_unified_memory_gpu_ids()),
     "vulkan_rows": B._run_vulkan_probe(None)}
o["wants"] = {str(g): B._amd_apu_wants_unified_memory(g) for g in (None, [0])}
open(sys.argv[3], "w").write(json.dumps(o, default=str))
'''

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
obs = {"state": a.state}
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    td = Path(td)
    try:
        win = sys.platform == "win32"
        name = f"app-{TAG}-" + ("windows-x64-vulkan.zip" if win else "linux-x64-vulkan.tar.gz")
        arc = td / name
        urllib.request.urlretrieve(f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/{name}", arc)
        app = td / "app"
        if win:
            with zipfile.ZipFile(arc) as z:
                z.extractall(app)
        else:
            with tarfile.open(arc) as t:
                t.extractall(app, filter="data")
        exe = next(p for p in app.rglob("llama-server.exe" if win else "llama-server") if p.is_file())
        res = td / "r.json"
        back = a.checkout / "studio" / "backend"
        r = subprocess.run([sys.executable, "-c", CHILD, str(back.resolve()), str(exe), str(res)],
                           cwd=back, capture_output=True, text=True, timeout=600)
        if res.is_file():
            obs.update(json.loads(res.read_text()))
        else:
            obs["error"] = f"rc={r.returncode} {r.stderr[-900:]}"
    except Exception as e:
        obs["error"] = f"{type(e).__name__}: {e}"[:600]
a.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
