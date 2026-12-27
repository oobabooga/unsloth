#!/usr/bin/env python3
"""Plain test processes, one variant each, started by a process that never touches the GPU. Head state only."""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--cells", default = "plain,diffusers,wait,sync,event,sleep,warm,nostream,raw,raw_wait,raw_sync,studio1,studio0,queues1"); p.add_argument("--rounds", type = int, default = 2); p.add_argument("--py", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
home = os.environ.get("UNSLOTH_STUDIO_HOME", ""); py = a.py or next((str(x) for x in (Path(home) / "unsloth_studio/Scripts/python.exe", Path(home) / "unsloth_studio/bin/python") if x.is_file()), sys.executable)
root = Path(a.checkout).resolve() / "studio/backend"; L = "tests/test_diffusion_lora_files.py"; T = L + "::test_lokr_attached_under_group_offload_moves_with_its_group"
first = ["tests/test_diffusion_lora_loader_correctness.py", "tests/test_lora_h3_kohya_keys.py"]; R["python"] = py
new = root / L; text = new.read_text(encoding = "utf-8"); was = text.replace("self.blocks[1](x * self.scale)", "self.blocks[1](x)").replace("            self.scale = torch.nn.Parameter(torch.ones(1))\n", ""); assert was != text or "old" not in a.cells.split(",")
(root / L.replace("files.py", "files_old.py")).write_text(was, encoding = "utf-8")
if subprocess.run([py, "-c", "import pytest, pytest_timeout, pytest_asyncio"], capture_output = True).returncode:
    # the Linux job's Studio has no pytest: into a folder of this run, never into that install
    kit = tempfile.mkdtemp(prefix = "pytest_kit_"); want = ["--target", kit, "pytest", "pytest-timeout", "pytest-asyncio", "httpx"]; uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv"); R["kit"] = []
    for cmd in ([uv, "pip", "install", "--python", py, *want], [py, "-m", "pip", "install", *want], [sys.executable, "-m", "pip", "install", *want]):
        try: q = subprocess.run(cmd, capture_output = True, text = True, timeout = 600)
        except OSError as e: R["kit"].append(repr(e)); continue
        R["kit"].append([q.returncode, q.stderr[-300:]])
        if q.returncode == 0: break
    os.environ["PYTHONPATH"] = os.pathsep.join(x for x in (kit, os.environ.get("PYTHONPATH")) if x); save()
    ok = subprocess.run([py, "-c", "import pytest, pytest_timeout, pytest_asyncio"], capture_output = True, text = True); R["kit_ok"] = [ok.returncode, ok.stderr[-300:]]; save()
    if ok.returncode: sys.exit("no pytest")
vae = Path(tempfile.gettempdir()) / "stream_first_use_vae.safetensors"
if "load_vae" in a.cells:
    import urllib.request
    if not vae.is_file() or vae.stat().st_size != 334643238: urllib.request.urlretrieve("https://huggingface.co/madebyollin/sdxl-vae-fp16-fix/resolve/main/diffusion_pytorch_model.safetensors", vae)
    R["vae_bytes"] = vae.stat().st_size; os.environ["STREAM_FILE"] = str(vae); save()
for r in range(a.rounds):
    for cell in a.cells.split(","):
        tag = f"{r}_" + cell.replace("@", "-").replace("=", "-"); junit = out.parent / f"{tag}.xml"; res = out.parent / f"{tag}.json"; env = dict(os.environ)
        name = cell.partition("@")[0]
        if name == "plain": sel = [*first, L]
        elif name == "old": sel = [*first, L.replace("files.py", "files_old.py")]
        elif name == "file": sel = ["tests/test_diffusion_stream_upload_wait.py"]
        else: sel = [*first, L, "--deselect", T.replace("/", os.sep) + "[False]", "--deselect", T.replace("/", os.sep) + "[True]", "tests/test_stream_first_use.py"]; env.update(STREAM_CELL = "diffusers" if cell == "queues1" else cell, STREAM_OUT = str(res))
        if cell == "queues1": env["GPU_MAX_HW_QUEUES"] = "1"
        if "@" in cell:
            # NAME@VAR=VALUE: the variant under an environment switch
            name, _, sets = cell.partition("@"); env["STREAM_CELL"] = name; env.update(kv.split("=") for kv in sets.split("@"))
        scratch = tempfile.mkdtemp(prefix = "stream_"); env.update({k: scratch for k in ("STREAM_TMP", "HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "HF_ASSETS_CACHE")}) if cell.startswith("load_") else None
        t = time.time(); done = None
        with open(out.parent / f"{tag}.log", "w") as f:
            q = subprocess.Popen([py, "-m", "pytest", "-q", "-rfE", "--color=no", f"--junitxml={junit}", "-o", "junit_family=xunit1", "--timeout", "900", "-o", "asyncio_default_fixture_loop_scope=function", *sel], cwd = root, env = env, stdout = f, stderr = subprocess.STDOUT)
            while q.poll() is None and time.time() - t < 420:
                time.sleep(0.5); done = done or (time.time() if junit.exists() and junit.stat().st_size else None)
                if done and time.time() - done > 12: break
            hung = q.poll() is None
            if hung: q.kill(); q.wait()
        shutil.rmtree(scratch, ignore_errors = True)
        text = (out.parent / f"{tag}.log").read_text(errors = "replace"); row = {"cell": cell, "round": r, "seconds": round(time.time() - t), "rc": "hung at exit" if hung else q.returncode, "last": next((l for l in reversed(text.splitlines()) if " passed" in l or " failed" in l), text[-300:]), "failed": [l[:150] for l in text.splitlines() if l.startswith(("FAILED", "ERROR"))]}
        if res.exists(): row.update({**json.loads(res.read_text()), "cell": cell})
        R["cells"].append(row); save(); print(json.dumps(row), flush = True)
vae.unlink(missing_ok = True); R["done"] = True; save()
