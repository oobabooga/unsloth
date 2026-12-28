#!/usr/bin/env python3
"""Loads a small GGUF through this checkout's LlamaCppBackend with the released Windows Vulkan package."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import traceback
import urllib.request
import zipfile
from pathlib import Path

ENV = "GGML_VK_UMA_DEVICE_LOCAL"
TAG = "b13729-mix-2232914"
ZIP = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-windows-x64-vulkan.zip"
GGUF = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"


def fetch(url, dest):
    if not dest.exists():
        part = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        part.replace(dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    out = a.out.resolve()
    obs = {"state": a.state, "platform": sys.platform}
    backend = None
    try:
        cache = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "apu27772"
        cache.mkdir(parents=True, exist_ok=True)
        gguf = fetch(GGUF, cache / "Qwen3-0.6B-Q4_K_M.gguf")
        pkg = cache / "pkg"
        if not pkg.exists():
            with zipfile.ZipFile(fetch(ZIP, cache / "pkg.zip")) as z:
                z.extractall(pkg)
        server = next(pkg.rglob("llama-server.exe"))
        os.environ["LLAMA_SERVER_PATH"] = str(server)
        os.environ.pop(ENV, None)
        sys.path.insert(0, str((a.checkout / "studio" / "backend").resolve()))
        import core.inference.llama_cpp as m

        obs["module"] = m.__file__
        B = m.LlamaCppBackend
        rows = B._run_vulkan_probe(str(server)) or []
        obs["devices"] = [{k: r.get(k) for k in ("name", "is_igpu", "type_known")} for r in rows]
        obs["fixed_bytes"] = B._igpu_dedicated_memory_bytes(rocm_fallback=False)

        spawned = []
        real = subprocess.Popen

        class Popen(real):
            def __init__(self, cmd, *p, **k):
                if isinstance(cmd, (list, tuple)) and "llama-server" in str(cmd[0]) and "--port" in map(str, cmd):
                    spawned.append((k.get("env") or os.environ).get(ENV))
                super().__init__(cmd, *p, **k)

        subprocess.Popen = Popen
        backend = B()
        obs["loaded"] = bool(backend.load_model(m.GgufLoadIntent(
            gguf_path=str(gguf), model_identifier="qwen3-0.6b", n_ctx=4096)))
        obs["switch_in_child"] = spawned
        obs["buffer_lines"] = [l.strip() for l in backend._stdout_lines if "device buffer, device-local" in l]
        body = {"prompt": "The capital of France is", "n_predict": 48, "temperature": 0, "seed": 1,
                "cache_prompt": False}
        headers = {"Content-Type": "application/json"}
        key = getattr(backend, "_api_key", None)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(backend.base_url + "/completion", json.dumps(body).encode(), headers)
        with urllib.request.urlopen(req, timeout=300) as r:
            answer = json.load(r)
        obs["answer_sha"] = hashlib.sha256(answer["content"].encode()).hexdigest()
        obs["answer_len"] = len(answer["content"])
        obs["tok_s"] = answer.get("timings", {}).get("predicted_per_second")
    except BaseException:
        obs["error"] = traceback.format_exc()[-3000:]
    finally:
        if backend is not None:
            try:
                backend.unload_model()
            except Exception as e:
                obs["unload_error"] = repr(e)
    out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
