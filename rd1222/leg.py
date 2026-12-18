"""One A/B leg: load a GGUF through Studio's own LlamaCppBackend.load_model (Auto placement) from
one source tree, read what llama-server placed where, time a fixed generation, unload.

Usage: leg.py <studio_backend_dir> <gguf_path> <out_json> <studio_home>
Stdout carries Studio's own log lines (the launch argv); the caller tees it to a file.
"""

import glob
import json
import os
import re
import sys
import time

backend_dir, gguf, out_json, home = sys.argv[1:5]
os.environ["UNSLOTH_STUDIO_HOME"] = home
os.makedirs(home, exist_ok = True)
sys.path.insert(0, backend_dir)

import httpx  # noqa: E402
import psutil  # noqa: E402

from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend  # noqa: E402

res = {"backend_dir": backend_dir, "gguf": gguf}
# Reporter's host readings (OS sees 31.6 GiB of a 128 GB APU, ~22 GiB available): override only the two values
# Studio's shared-memory cap reads. The GPU, llama.cpp, the model and the placement stay real.
_ft, _fa = os.environ.get("RD_FAKE_TOTAL_MIB"), os.environ.get("RD_FAKE_AVAIL_MIB")
if _ft and _fa:
    LlamaCppBackend._total_system_memory_mib = staticmethod(lambda: int(_ft))
    LlamaCppBackend._available_system_memory_mib = staticmethod(lambda: int(_fa))
    res["simulated_host"] = {"total_mib": int(_ft), "available_mib": int(_fa)}
vm = psutil.virtual_memory()
res["host_before"] = {"total_mib": vm.total >> 20, "available_mib": vm.available >> 20}
try:
    res["swap_used_mib"] = psutil.swap_memory().used >> 20
except Exception:
    pass

b = LlamaCppBackend()
intent = GgufLoadIntent(
    model_identifier = "unsloth/Qwen4-35B-A3B-GGUF",
    gguf_path = gguf,
    hf_variant = "UD-Q4_K_XL",
    n_ctx = 0,  # Auto context, as a UI load with no context typed
    gpu_memory_mode = "auto",
    n_parallel = 4,
    n_parallel_from_default = True,
)
t0 = time.time()
try:
    ok = b.load_model(intent)
except Exception as e:  # noqa: BLE001
    ok = False
    res["load_error"] = "%s: %s" % (type(e).__name__, e)
res["load_ok"] = bool(ok)
res["load_s"] = round(time.time() - t0, 1)

logs = sorted(glob.glob(os.path.join(home, "logs", "llama-server", "*.log")), key = os.path.getmtime)
res["server_logs"] = logs
text = ""
for p in logs:
    with open(p, encoding = "utf-8", errors = "replace") as f:
        text += f.read()
last = text.rfind("load_tensors: offloaded")
tail = text[last:] if last >= 0 else text
m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", tail)
res["offloaded"] = list(m[-1]) if m else None
bufs = re.findall(r"(\S+) model buffer size =\s*([\d.]+) MiB", tail)
res["model_buffers"] = bufs
res["gpu_model_mib"] = round(sum(float(v) for k, v in bufs if re.fullmatch(r"Vulkan\d+", k)), 1) if bufs else None
res["host_model_mib"] = round(sum(float(v) for k, v in bufs if not re.fullmatch(r"Vulkan\d+", k)), 1) if bufs else None
kv = re.findall(r"(\S+) KV buffer size =\s*([\d.]+) MiB", tail)
res["kv_buffers"] = kv
res["device_info"] = (re.findall(r"(- Vulkan0\s*:[^\n]+)", text) or [None])[-1]
res["fit_lines"] = re.findall(r"(common_params_fit[^\n]+)", text)[-6:]
res["n_ctx_log"] = (re.findall(r"n_ctx(?:_seq)?\s*=\s*(\d+)", tail) or [None])[0]

if ok:
    res["ctx_studio"] = getattr(b, "_effective_context_length", None) or getattr(b, "context_length", None)
    hdr = {"Authorization": "Bearer %s" % b._api_key} if getattr(b, "_api_key", None) else {}
    body = {
        "messages": [{"role": "user", "content": "Write a 300 word story about a lighthouse keeper."}],
        "max_tokens": 256,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    gens = []
    for _ in range(2):
        try:
            t = time.time()
            r = httpx.post(b.base_url + "/v1/chat/completions", json = body, headers = hdr, timeout = 900)
            j = r.json()
            tim = j.get("timings") or {}
            gens.append(
                {
                    "status": r.status_code,
                    "wall_s": round(time.time() - t, 2),
                    "completion_tokens": (j.get("usage") or {}).get("completion_tokens"),
                    "predicted_per_second": tim.get("predicted_per_second"),
                    "prompt_per_second": tim.get("prompt_per_second"),
                }
            )
        except Exception as e:  # noqa: BLE001
            gens.append({"error": "%s: %s" % (type(e).__name__, e)})
    res["gens"] = gens
    try:
        proc = psutil.Process(b._process.pid) if getattr(b, "_process", None) else None
        if proc:
            mi = proc.memory_info()
            res["server_rss_mib"] = mi.rss >> 20
    except Exception as e:  # noqa: BLE001
        res["server_rss_err"] = str(e)
vm = psutil.virtual_memory()
res["host_loaded"] = {"available_mib": vm.available >> 20}
try:
    b.unload_model()
except Exception as e:  # noqa: BLE001
    res["unload_error"] = str(e)
with open(out_json, "w", encoding = "utf-8") as f:
    json.dump(res, f, indent = 1)
print("LEG_RESULT " + json.dumps(res), flush = True)
