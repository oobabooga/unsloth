#!/usr/bin/env python3
"""Loads a small GGUF that declares 1,048,576 tokens through this checkout's Studio backend (Vulkan llama-server)."""
import argparse, json, os, struct, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path

GGUF = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-Q4_K_M.gguf"
TAG = "b13656-mix-4a00bd3"
ZIP = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-windows-x64-vulkan.zip"
CASES = {  # model, n_ctx (0 = automatic)
    "small_auto": ("plain", 0), "auto_1": ("million", 0), "auto_2": ("million", 0),
    "user_131072": ("million", 131072), "user_900000": ("million", 900000),
}

def fetch(url, dest):
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dest)
    return dest

def assets(root):
    root.mkdir(parents = True, exist_ok = True)
    plain = fetch(GGUF, root / "Qwen3-0.6B-Q4_K_M.gguf")
    million = root / "Qwen3-0.6B-million-Q4_K_M.gguf"
    if not million.exists():
        data = bytearray(plain.read_bytes())
        key = b"qwen3.context_length"
        at = data.index(key) + len(key)
        assert struct.unpack_from("<I", data, at)[0] == 4, "not a u32"
        struct.pack_into("<I", data, at + 4, 1048576)
        million.write_bytes(data)
    if not (root / "vk").exists():
        with zipfile.ZipFile(fetch(ZIP, root / "vk.zip")) as z:
            z.extractall(root / "vk")
    server = next((root / "vk").rglob("llama-server.exe"))
    return {"plain": str(plain), "million": str(million)}, str(server)

def child(backend_dir, model, n_ctx, out):
    sys.path.insert(0, backend_dir)
    import logging
    logging.basicConfig(level = logging.INFO, stream = sys.stdout)
    starts, real = [], subprocess.Popen
    class Popen(real):
        def __init__(self, args, *a, **k):
            super().__init__(args, *a, **k)
            argv = [str(x) for x in args] if isinstance(args, (list, tuple)) else [str(args)]
            if "llama-server" in argv[0] and ("-m" in argv or "--model" in argv):
                starts.append((argv, self))
    subprocess.Popen = Popen
    from core.inference import llama_cpp as lc
    import utils.hardware.hardware as hw
    obs = {"file": lc.__file__}
    b = lc.LlamaCppBackend()
    try:
        row = b._run_vulkan_probe(os.environ["LLAMA_SERVER_PATH"])
        obs["pc"] = {"vulkan": row, "ram_mib": b._total_system_memory_mib(),
                     "own_mib": (b._igpu_dedicated_memory_bytes(rocm_fallback = False) or 0) >> 20,
                     "held_mib": (hw.windows_amd_others_bytes() or 0) >> 20}
        rows = b._get_gpu_memory(os.environ["LLAMA_SERVER_PATH"], for_llama_server = True)
        obs["pc"]["rows"] = rows
        obs["pc"]["net"] = b._net_of_windows_amd_others(rows, os.environ["LLAMA_SERVER_PATH"], True)
        t = time.time()
        try:
            obs["loaded"] = bool(b.load_model(lc.GgufLoadIntent(
                model_identifier = Path(model).stem, gguf_path = model, n_ctx = n_ctx,
                n_parallel = 4, n_parallel_from_default = True)))
        except Exception as e:
            obs["loaded"], obs["error"] = False, f"{type(e).__name__}: {e}"[:600]
        obs["seconds"] = round(time.time() - t, 1)
        obs["held_after_mib"] = (hw.windows_amd_others_bytes() or 0) >> 20
        obs["context_length"] = b.context_length
        obs["starts"] = [{"argv": a, "exit": p.poll()} for a, p in starts]
    except Exception:
        obs["probe_error"] = traceback.format_exc()[-2000:]
    finally:
        Path(out).write_text(json.dumps(obs, default = str), encoding = "utf-8")
        b.unload_model()

def main():
    if sys.argv[1] == "--child":
        return child(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    root = Path(os.environ["RUNNER_TEMP"]) / "halo_assets"
    models, server = assets(root)
    env = {**os.environ, "LLAMA_SERVER_PATH": server, "PYTHONIOENCODING": "utf-8",
           "UNSLOTH_STUDIO_HOME": str(root / f"home_{a.state}")}
    backend = str((a.checkout / "studio" / "backend").resolve())
    obs = {"state": a.state, "server": server, "cases": {}}
    for name, (model, n_ctx) in CASES.items():
        res = root / f"{a.state}_{name}.json"
        print(f"=== {name}", flush = True)
        try:
            r = subprocess.run([sys.executable, __file__, "--child", backend, models[model], str(n_ctx), str(res)],
                               cwd = backend, env = env, timeout = 900)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        case = json.loads(res.read_text(encoding = "utf-8")) if res.is_file() else {"probe_error": "no result"}
        case.update(rc = rc, asked = n_ctx)
        obs["cases"][name] = case
        subprocess.run(["taskkill", "/F", "/IM", "llama-server.exe"], capture_output = True)
        time.sleep(8)
        a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0

if __name__ == "__main__":
    sys.exit(main())
