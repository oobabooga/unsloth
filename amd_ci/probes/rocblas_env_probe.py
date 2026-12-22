#!/usr/bin/env python3
"""Probe: llama-server on Windows ROCm under the env THIS checkout's Studio builds, with a HIP SDK at HIP_PATH.

The published bundle is laid out as the installer lays it out. The SDK's kernel folder is AMD's own, taken from
another published family bundle (gfx908: no kernels for this card) or from the gfx1151 one. Observes only.
"""
import argparse, base64, json, os, re, shutil, socket, struct, subprocess, sys, time, urllib.request, zipfile, zlib
from pathlib import Path

HF = "https://huggingface.co/ggml-org"
PROMPT = "Once upon a time there was a little girl named Lily. " * 4


def fetch(url, dest):
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        for i in range(4):
            try:
                with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(15)
        tmp.replace(dest)
    return dest


def bundle(cache, rel, gfx):
    out = cache / gfx
    if not (out / ".done").exists():
        arc = fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{rel}/app-{rel}-windows-x64-rocm-{gfx}.zip", cache / f"{gfx}.zip")
        shutil.rmtree(out, ignore_errors=True)
        with zipfile.ZipFile(arc) as z:
            z.extractall(out)
        (out / ".done").write_text("")
    return out


def png():
    raw = b"".join(b"\0" + b"".join(bytes((x * 4 % 256, y * 4 % 256, 120)) for x in range(64)) for y in range(64))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
                            + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")).decode()


def post(url, body):
    q = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=300) as r:
        return json.loads(r.read())


def serve(exe, env, model, log, ngl="99", mmproj=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-ngl", ngl, "-fa", "off",
           "-c", "2048", "-np", "1", "--no-warmup", "-lv", "4", "--fit", "off"]
    if mmproj:
        cmd += ["--mmproj", str(mmproj), "--jinja"]
    res = {"ready": False, "answered": False, "text": None}
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(exe.parent))
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(360):
                if p.poll() is not None:
                    break
                try:
                    urllib.request.urlopen(base + "/health", timeout=2).close()
                    res["ready"] = True
                    break
                except Exception:
                    time.sleep(0.5)
            if res["ready"]:
                try:
                    if mmproj:
                        r = post(base + "/v1/chat/completions", {"temperature": 0, "max_tokens": 16, "messages": [{"role": "user", "content": [
                            {"type": "text", "text": "Describe."}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png()}}]}]})
                        res["text"] = r["choices"][0]["message"]["content"]
                    else:
                        res["text"] = post(base + "/completion", {"prompt": PROMPT, "temperature": 0, "n_predict": 32})["content"]
                    res["answered"] = True
                except Exception as e:
                    res["error"] = repr(e)[:200]
                time.sleep(1)
            res["alive_after"] = p.poll() is None
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()
    res["exit"] = hex(p.returncode & 0xFFFFFFFF) if not res.get("alive_after") else None
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    res["on_rocm"] = bool(re.search(r"ROCm\d+ model buffer size", text))
    res["rocblas_error"] = next((l.strip()[:300] for l in text.splitlines() if "rocblas error" in l.lower()), None)
    res["tail"] = text.splitlines()[-6:]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--release", default="b13171-mix-b01aa90")
    a = ap.parse_args()
    root = Path(os.environ.get("AMD_CI_WORK") or a.out.parent)
    cache = root / "rb_cache"
    cache.mkdir(parents=True, exist_ok=True)
    work = root / f"rb_{a.state}"
    shutil.rmtree(work, ignore_errors=True)

    own, other = bundle(cache, a.release, "gfx1151"), bundle(cache, a.release, "gfx908")
    model = fetch(f"{HF}/tiny-llamas/resolve/main/stories15M.gguf", cache / "m.gguf")
    vlm = fetch(f"{HF}/tinygemma3-GGUF/resolve/main/tinygemma3-Q8_0.gguf", cache / "v.gguf")
    mmp = fetch(f"{HF}/tinygemma3-GGUF/resolve/main/mmproj-tinygemma3.gguf", cache / "p.gguf")

    exes = {}
    for name in ("current", "older"):
        d = work / name / "llama.cpp" / "build" / "bin" / "Release"
        shutil.copytree(own, d)
        exes[name] = d / "llama-server.exe"
    shutil.rmtree(work / "older" / "llama.cpp" / "build" / "bin" / "Release" / "rocblas")
    sdks = {}
    for name, src in (("without", other), ("with", own)):
        shutil.copytree(src / "rocblas" / "library", work / f"sdk_{name}" / "bin" / "rocblas" / "library")
        sdks[name] = str(work / f"sdk_{name}")

    sys.path.insert(0, str(a.checkout / "studio" / "backend"))
    import core.inference.llama_cpp as L

    def env_for(exe, sdk, user=None):
        for k in ("HIP_PATH", "ROCM_PATH", "ROCBLAS_TENSILE_LIBPATH"):
            os.environ.pop(k, None)
        if sdk:
            os.environ["HIP_PATH"] = sdk
        if user:
            os.environ["ROCBLAS_TENSILE_LIBPATH"] = user
        return L.LlamaCppBackend._llama_server_env_for_binary(str(exe))

    obs = {"state": a.state, "release": a.release, "module": L.__file__,
           "sdk_without_files": sorted({m for p in Path(sdks["without"]).rglob("*") for m in re.findall(r"gfx\w+?(?=[._]|$)", p.name)})[:12], "cells": {}}
    logs = a.out.parent
    cells = {
        "current+sdk_without": ("current", sdks["without"], None),
        "current+sdk_with": ("current", sdks["with"], None),
        "current+no_sdk": ("current", None, None),
        "current+user_value": ("current", sdks["without"], str(own / "rocblas" / "library")),
        "older+sdk_with": ("older", sdks["with"], None),
        "older+sdk_without": ("older", sdks["without"], None),
    }
    for name, (exe, sdk, user) in cells.items():
        env = env_for(exes[exe], sdk, user)
        r = serve(exes[exe], env, model, logs / f"{a.state}_{name}.log")
        r["libpath"] = (env.get("ROCBLAS_TENSILE_LIBPATH") or "").replace(str(root), "...") or None
        obs["cells"][name] = r
    env = env_for(exes["current"], sdks["without"])
    obs["cells"]["image+sdk_without"] = serve(exes["current"], env, vlm, logs / f"{a.state}_image.log", mmproj=mmp)
    obs["cpu"] = serve(exes["current"], dict(env, HIP_VISIBLE_DEVICES="-1"), model, logs / f"{a.state}_cpu.log", ngl="0")
    a.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
