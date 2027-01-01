#!/usr/bin/env python3
"""Starts llama-server with the environment this checkout's Studio picks and times long Gemma 4 prompts on Vulkan."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

HF = "https://huggingface.co/unsloth/gemma-4-{m}-it-GGUF/resolve/main/gemma-4-{m}-it-UD-Q4_K_XL.gguf"
REL = "https://github.com/unslothai/llama.cpp/releases/download/{t}/app-{t}-windows-x64-vulkan.zip"
MIN_FREE_RAM = 4 << 30
NAMES = ["Alder", "Birch", "Cedar", "Dogwood"]


class MemStatus(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
        (n, ctypes.c_ulonglong) for n in ("total", "avail", "tp", "ap", "tv", "av", "ae")]


def free_ram() -> int:
    m = MemStatus()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout = 600) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        tmp.replace(dest)
    return dest


def prompt(n_lines: int, seed: int):
    lines = [f"Note {i}: box {(i * 7919 + seed) % 9973} went to shelf {(i * 31 + seed) % 97} in the morning."
             for i in range(n_lines)]
    codes = {}
    for k, name in enumerate(NAMES):
        codes[name] = str(1000 + (seed * 1237 + k * 2741) % 9000)
        lines.insert(int(n_lines * (0.1 + 0.25 * k)), f"The code of depot {name} is {codes[name]}.")
    who = NAMES[seed % 4]
    return "\n".join(lines) + f"\n\nWhat is the code of depot {who}? Reply with the number only.", codes[who]


def post(base: str, payload: dict) -> dict:
    req = urllib.request.Request(base + "/v1/chat/completions", data = json.dumps(payload).encode(),
                                 headers = {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout = 900) as r:
        return json.loads(r.read().decode())


def serve(exe: Path, model: Path, log: Path, lc, arch: str) -> dict:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    cmd = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "--parallel", "1",
           "--flash-attn", "on", "-c", "40960", "-ngl", "-1", "--fit", "off", "--jinja", "-lv", "4",
           "--chat-template-kwargs", '{"enable_thinking": false}']
    env = dict(os.environ)
    done = lc._pin_opt_in_env(cmd, env, architecture = arch, backend = "vulkan", n_gpus = 1)
    res: dict = {"switches": {k: env[k] for k in done}, "value": env.get("GGML_VK_FA_DIRECT_512"), "ready": False,
                 "rows": [], "write": [], "min_free_ram_mib": None, "stopped_by_watcher": False}
    low = [free_ram()]
    stop = threading.Event()
    with open(log, "w", encoding = "utf-8") as lf:
        proc = subprocess.Popen(cmd, stdout = lf, stderr = subprocess.STDOUT, env = env, cwd = str(exe.parent))

        def watch():
            while not stop.wait(0.25):
                low[0] = min(low[0], free_ram())
                if low[0] < MIN_FREE_RAM:
                    res["stopped_by_watcher"] = True
                    proc.kill()
                    return

        threading.Thread(target = watch, daemon = True).start()
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(base + "/health", timeout = 2) as r:
                        if r.status == 200:
                            res["ready"] = True
                            break
                except Exception:  # noqa: BLE001
                    time.sleep(0.5)
            if res["ready"]:
                one = {"temperature": 0, "cache_prompt": False}
                post(base, {**one, "max_tokens": 4, "messages": [{"role": "user", "content": prompt(200, 9)[0]}]})
                for size, n in (("8k", 330), ("30k", 1250)):
                    for seed in range(1, 5):
                        text, want = prompt(n, seed)
                        r = post(base, {**one, "max_tokens": 16, "messages": [{"role": "user", "content": text}]})
                        got = r["choices"][0]["message"].get("content") or ""
                        t = r["timings"]
                        res["rows"].append({"size": size, "tokens": t["prompt_n"], "tps": t["prompt_per_second"],
                                            "want": want, "got": got[:60], "right": want in got})
                time.sleep(20)
                for _ in range(3):
                    r = post(base, {**one, "max_tokens": 256, "messages": [
                        {"role": "user", "content": "Write a long story about a lighthouse keeper."}]})
                    res["write"].append(r["timings"]["predicted_per_second"])
        except Exception as e:  # noqa: BLE001
            res["error"] = repr(e)[:300]
        finally:
            stop.set()
            res["alive"] = proc.poll() is None
            if res["alive"]:
                proc.kill()
            proc.wait()
    text = log.read_text(encoding = "utf-8", errors = "replace")
    res["min_free_ram_mib"] = low[0] >> 20
    res["shader_line"] = "selected direct512 CM1 prefill" in text
    res["device"] = next((x[:300] for x in text.splitlines() if re.search(r"ggml_vulkan: 0 = ", x)), None)
    res["vulkan_buffer"] = re.findall(r"Vulkan\d+ model buffer size = *([\d.]+ MiB)", text)
    res["log_tail"] = text.splitlines()[-8:]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--release", default = "b13749-mix-44a481a")
    args = ap.parse_args()

    sys.path.insert(0, str(args.checkout / "studio" / "backend"))
    from core.inference import llama_cpp as lc
    from utils.models.gguf_metadata import read_gguf_architecture

    cache = Path(os.environ.get("AMD_CI_WORK") or args.out.parent) / "vk512_cache"
    cache.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "release": args.release, "llama_cpp_py": lc.__file__, "models": {}}
    bundle = cache / args.release
    if not bundle.exists():
        with zipfile.ZipFile(fetch(REL.format(t = args.release), cache / "bundle.zip")) as z:
            z.extractall(bundle)
    exe = next(bundle.rglob("llama-server.exe"))
    for m in ("E2B", "E4B"):
        model = fetch(HF.format(m = m), cache / f"{m}.gguf")
        starts = [serve(exe, model, args.out.parent / f"{args.state}_{m}_{i}.log", lc, read_gguf_architecture(str(model)))
                  for i in range(2)]
        med = {}
        for size in ("8k", "30k"):
            v = [r["tps"] for s in starts for r in s["rows"] if r["size"] == size]
            med[size] = round(statistics.median(v), 1) if v else None
        w = [x for s in starts for x in s["write"]]
        med["write"] = round(statistics.median(w), 1) if w else None
        obs["models"][m] = {"median": med, "starts": starts}
    args.out.write_text(json.dumps(obs, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
