#!/usr/bin/env python3
"""Probe: DiffusionGemma on a real Vulkan GPU, launched by THIS checkout's fit (unsloth#6528).

Records Studio's Auto split for a GGUF 1.3x the free memory and for one a tenth of it, then runs
the released Vulkan visual server on a tiny GGUF with the CUDA mask empty at two splits."""
import argparse, json, os, re, shutil, subprocess, sys, tarfile, urllib.request, zipfile
from pathlib import Path

REL = "b13683-mix-249bb36"
BASE = f"https://github.com/unslothai/llama.cpp/releases/download/{REL}/"


def get(url, dest):
    if not dest.exists():
        with urllib.request.urlopen(url, timeout = 900) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    return dest


def unpack(arc, out):
    if not out.exists():
        out.mkdir(parents = True)
        if arc.suffix == ".zip":
            zipfile.ZipFile(arc).extractall(out)
        else:
            with tarfile.open(arc) as t:
                t.extractall(out, filter = "data")
    return out


def find(root, name):
    return next(p for p in root.rglob(name) if p.is_file())


def tiny(cache):
    gguf = cache / "tiny.gguf"
    if not gguf.exists():
        from huggingface_hub import snapshot_download
        src = unpack(get(BASE + f"llama.cpp-source-{REL}.tar.gz", cache / "src.tar.gz"), cache / "src")
        conv = find(src, "convert_hf_to_gguf.py")
        model = snapshot_download("trl-internal-testing/tiny-DiffusionGemmaForBlockDiffusion", local_dir = str(cache / "tiny"))
        env = {**os.environ, "PYTHONPATH": str(conv.parent / "gguf-py"), "PYTHONUTF8": "1", "CUDA_VISIBLE_DEVICES": ""}
        r = subprocess.run([sys.executable, str(conv), model, "--outfile", str(gguf), "--outtype", "f16"],
                           env = env, capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = 900)
        if r.returncode:
            raise RuntimeError(r.stderr[-1500:])
    return gguf


def run_server(binary, gguf, ngl, cache):
    req = cache / "req.json"
    req.write_text(json.dumps({"seed": 3, "n_blocks": 1, "messages": [{"role": "user", "content": "Hi"}]}), encoding = "utf-8")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "NGL": str(ngl), "MAXTOK": "1024",
           "LD_LIBRARY_PATH": str(binary.parent) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", "")}
    r = subprocess.run([str(binary), str(gguf)], input = f"{req}\nQUIT\n", env = env, capture_output = True,
                       text = True, encoding = "utf-8", errors = "replace", timeout = 600)
    log = r.stderr
    off = re.search(r"offloaded (\d+)/(\d+) layers", log)
    return {"rc": r.returncode, "offloaded": off.group(0) if off else None,
            "vulkan_buffer": re.findall(r"Vulkan\d+\s+model buffer size\s*=\s*[\d.]+ MiB", log),
            "committed": bool(re.search(r"^C 0 ", r.stdout, re.M)), "err": re.findall(r"^ERR.*", r.stdout, re.M),
            "devices": re.findall(r"ggml_vulkan: \d+ = .*", log)[:4], "tail": log[-800:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    obs = {"state": a.state}
    cache = Path(os.environ.get("RUNNER_TEMP", ".")).resolve() / "dg_vulkan"
    cache.mkdir(parents = True, exist_ok = True)
    win = os.name == "nt"
    ext = "zip" if win else "tar.gz"
    name = f"app-{REL}-{'windows' if win else 'linux'}-x64-vulkan.{ext}"
    bundle = unpack(get(BASE + name, cache / f"bundle.{ext}"), cache / "bundle")
    exe = ".exe" if win else ""
    server = find(bundle, "llama-server" + exe)
    sys.path.insert(0, str(a.checkout / "studio" / "backend"))
    from core.inference.llama_cpp import LlamaCppBackend as L
    L._find_llama_server_binary = staticmethod(lambda *_a, **_k: str(server))
    obs["is_vulkan"] = L._is_vulkan_backend(str(server))
    rows = L._get_gpu_memory(str(server))
    obs["rows"] = [list(r) for r in rows]
    b = L()
    b._n_layers, b._n_heads = 30, 16
    os.environ.pop("NGL", None)
    free = max((r[1] for r in rows), default = 0)
    obs["fit"] = {}
    for label, factor in (("oversized", 1.3), ("small", 0.1)):
        L._get_gguf_size_bytes = staticmethod(lambda _p, _f = factor: int(free * _f * 1024 * 1024))
        for gpu in ("", "0"):
            obs["fit"][f"{label}/gpu={gpu!r}"] = b._diffusion_fit_ngl("/m.gguf", gpu, 4096, pinned = False)
    gguf = tiny(cache)
    vs = find(bundle, "llama-diffusion-gemma-visual-server" + exe)
    obs["runner"] = {str(n): run_server(vs, gguf, n, cache) for n in (1, 99)}
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")


if __name__ == "__main__":
    main()
