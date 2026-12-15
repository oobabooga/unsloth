"""PR 1429 (ExLlamaV3 on ROCm) probe. Run with cwd = <checkout>/studio/backend. Nothing stubbed."""

import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())
from core.inference import engine_install, engine_specs  # noqa: E402

step = sys.argv[1]


def gate():
    print("gpu_platform() =", repr(engine_install.gpu_platform()))
    print("support_reason('tabbyapi') =", repr(engine_install.support_reason("tabbyapi")))
    if hasattr(engine_install, "server_rocm_targets"):
        print("server_rocm_targets() =", repr(engine_install.server_rocm_targets()))
    else:
        print("server_rocm_targets: not on this commit")


def install(env_path):
    if engine_install.gpu_platform() != "rocm":
        sys.exit(f"gpu_platform() is {engine_install.gpu_platform()!r}, not 'rocm'; stopping")
    env_path = Path(env_path)
    env_path.mkdir(parents=True, exist_ok=True)
    env = engine_install.install_environment()
    print("install env UV_CACHE_DIR =", env.get("UV_CACHE_DIR"), flush=True)

    def run(argv, cwd=None):
        argv = [str(a) for a in argv]
        print("\n$ " + " ".join(argv), flush=True)
        t = time.time()
        proc = subprocess.run(argv, cwd=cwd, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace")
        lines = proc.stdout.splitlines()
        print("\n".join(lines[-40:]))
        print(f"[rc={proc.returncode}, {time.time() - t:.1f}s]", flush=True)
        if proc.returncode:
            sys.exit(f"step failed: rc={proc.returncode}")
        return proc.stdout

    def progress(stage, text):
        print(f"[progress] {stage}: {text}", flush=True)

    t = time.time()
    engine_specs.SERVER_ENGINES["tabbyapi"].install(env_path, run, progress)
    print(f"install total {time.time() - t:.1f}s")


def get(port, key, path):
    import httpx
    return httpx.get(f"http://127.0.0.1:{port}{path}", headers={"Authorization": f"Bearer {key}"}, timeout=10)


def load(env_path, model_path, workdir):
    import httpx
    from core.inference.engine_specs import Launch

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    key = secrets.token_hex(16)
    launch = Launch(
        env_path=Path(env_path), model_path=str(model_path),
        served_name="async0x42/Qwen3-0.6B-exl3_4.0bpw", port=port, key=key,
        context=2048, gpu_ids=[0], workdir=workdir,
    )
    cmd = engine_specs.SERVER_ENGINES["tabbyapi"].command(launch)
    argv = [str(a) for a in cmd.argv]
    print("$ " + " ".join(argv), flush=True)
    env = {**os.environ, **cmd.env, "HIP_VISIBLE_DEVICES": "0"}
    log_path = workdir / "tabby.log"
    log = open(log_path, "w")
    t0 = time.time()
    proc = subprocess.Popen(argv, cwd=cmd.cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    model = None
    try:
        while time.time() - t0 < 300:
            if proc.poll() is not None:
                break
            try:
                r = get(port, key, "/v1/model")
                if r.status_code == 200 and r.json().get("id"):
                    model = r.json()
                    break
            except (httpx.HTTPError, ValueError):
                pass
            time.sleep(1)
        load_s = time.time() - t0
        if model is None:
            log.flush()
            print("".join(open(log_path, errors="replace").readlines()[-60:]))
            sys.exit(f"not ready after {load_s:.0f}s (server rc={proc.poll()})")
        print(f"GET /v1/model ready in {load_s:.1f}s from launch: {json.dumps(model)[:300]}", flush=True)
        t = time.time()
        r = httpx.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": model["id"], "max_tokens": 64,
                  "messages": [{"role": "user", "content": "Write one sentence about sloths."}]},
            timeout=180,
        )
        print(f"POST /v1/chat/completions HTTP {r.status_code} in {time.time() - t:.2f}s")
        body = r.json()
        print("reply:", repr(body["choices"][0]["message"]["content"]))
        print("usage:", body.get("usage"))
        time.sleep(1)
    finally:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        print("--- tabby.log (filtered) ---")
        for line in open(log_path, errors="replace"):
            low = line.lower()
            if any(k in low for k in ("t/s", "metrics", "loaded", "loading", "error", "traceback",
                                      "rocm", "hip", "device", "exllamav3")):
                print(line.rstrip()[:400])
        print("server exit code:", proc.returncode)


{"gate": lambda: gate(),
 "install": lambda: install(sys.argv[2]),
 "load": lambda: load(*sys.argv[2:5])}[step]()
