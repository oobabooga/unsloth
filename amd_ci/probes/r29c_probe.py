#!/usr/bin/env python3
"""ggml's Vulkan matmul per weight type through the published engine's own libraries: as is, without cooperative matrix, without integer dot product too. No model. Head state only."""
import argparse, json, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--seconds", type = int, default = 90); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "arms": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "r29c_work"; W.mkdir(parents = True, exist_ok = True)
TAG = "master-982-0518b34-u9a9d80d"; ZIP = f"sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"; REL = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/"
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD")) and not k.startswith("GGML_VK_")}; ENV.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
OFF1 = {"GGML_VK_DISABLE_COOPMAT": "1", "GGML_VK_DISABLE_COOPMAT2": "1"}; OFF2 = {**OFF1, "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT": "1"}
ARMS = [("as_is", {}), ("no_coopmat", OFF1), ("no_coopmat_no_intdot", OFF2), ("no_coopmat_no_intdot_2", OFF2), ("no_coopmat_2", OFF1), ("as_is_2", {})]
try:
    subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(W / ZIP), REL + ZIP], check = True, env = ENV); d = W / "engine"; zipfile.ZipFile(W / ZIP).extractall(d); so = next(x for x in d.rglob("libggml-vulkan.so") if x.is_file())
    for name, env in ARMS:
        t = time.time(); j = out.parent / f"r29c_{name}.json"
        q = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "r29c" / "mm.py"), str(so), str(so.parent), str(j)], env = {**ENV, **env, "LD_LIBRARY_PATH": str(so.parent), "MM_SECONDS": str(a.seconds)}, capture_output = True, text = True, timeout = a.seconds + 240)
        m = json.loads(j.read_text()) if j.exists() else {}
        R["arms"].append({"arm": name, "rc": q.returncode, "s": round(time.time() - t), "device": [x[-260:] for x in (q.stderr + q.stdout).splitlines() if re.search(r"ggml_vulkan: \d+ = ", x)][:2], "block_ms": m.get("block_ms"), "cut": m.get("cut"), "tail": None if q.returncode == 0 else (q.stdout + q.stderr)[-900:]}); save(); print(json.dumps(R["arms"][-1]), flush = True)
    R["done"] = True
except Exception: import traceback; R["error"] = traceback.format_exc()[-1500:]; print(R["error"], flush = True)
save(); shutil.rmtree(W, ignore_errors = True)
