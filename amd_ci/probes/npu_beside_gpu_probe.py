#!/usr/bin/env python3
"""Probe (#23749): with Keep multiple models loaded = Always, can an NPU model and a GGUF on the
GPU stay loaded together, in either load order? Drives this state's Studio over HTTP; observes only."""

from __future__ import annotations

import argparse
import json
import os
import platform
import secrets
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

GGUF = ("unsloth/Qwen3-0.6B-GGUF", "Q4_K_M")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Api:
    def __init__(self, base: str):
        self.base, self.token = base, None

    def call(self, method: str, path: str, body=None, timeout: float = 600.0, stream: bool = False):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data = data, method = method)
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(req, timeout = timeout) as resp:
                if stream:
                    events = []
                    for raw in resp:
                        line = raw.decode("utf-8", "replace").strip()
                        if line.startswith("data:"):
                            try:
                                events.append(json.loads(line[5:].strip()))
                            except ValueError:
                                pass
                    return resp.status, events[-3:]
                text = resp.read().decode("utf-8", "replace")
                status = resp.status
        except urllib.error.HTTPError as exc:
            text, status = exc.read().decode("utf-8", "replace"), exc.code
        except Exception as exc:  # noqa: BLE001
            return None, f"{type(exc).__name__}: {exc}"
        try:
            return status, json.loads(text)
        except ValueError:
            return status, text[:2000]


def _npu_facts(checkout: Path) -> dict:
    facts: dict = {"platform": platform.platform()}
    accel = Path("/dev/accel")
    if accel.is_dir():
        facts["dev_accel"] = sorted(p.name for p in accel.iterdir())
    if sys.platform.startswith("linux"):
        facts["amdxdna_module"] = Path("/sys/module/amdxdna").exists()
        try:
            import resource

            facts["memlock"] = resource.getrlimit(resource.RLIMIT_MEMLOCK)
        except Exception as exc:  # noqa: BLE001
            facts["memlock"] = str(exc)
    code = (
        "import json,sys; sys.path.insert(0, sys.argv[1]);"
        "from utils.hardware.npu import detect_amd_npu; print(json.dumps(detect_amd_npu()))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(checkout / "studio" / "backend")],
        capture_output = True, text = True, timeout = 120,
    )
    try:
        facts["detect"] = json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        facts["detect_error"] = (out.stdout + out.stderr)[-2000:]
    return facts


def _ids(api: Api) -> list:
    status, body = api.call("GET", "/api/inference/loaded-models", timeout = 60)
    if status != 200 or not isinstance(body, dict):
        return [f"error {status}: {str(body)[:300]}"]
    return [entry.get("id") for entry in body.get("data", [])]


def _chat(api: Api, model: str) -> dict:
    status, body = api.call(
        "POST", "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 16},
        timeout = 600,
    )
    reply = None
    if isinstance(body, dict) and body.get("choices"):
        reply = (body["choices"][0].get("message") or {}).get("content")
    return {"status": status, "model": body.get("model") if isinstance(body, dict) else None,
            "reply": (reply or "")[:200], "error": None if status == 200 else str(body)[:600]}


def _unload_all(api: Api) -> None:
    for model in _ids(api):
        if isinstance(model, str) and not model.startswith("error"):
            api.call("POST", "/api/inference/unload", {"model_path": model}, timeout = 300)


def _scenario(api: Api, first: dict, second: dict) -> dict:
    out: dict = {}
    _unload_all(api)
    out["first_load"] = api.call("POST", "/api/inference/load", first, timeout = 1800)[0]
    out["after_first"] = _ids(api)
    status, body = api.call("POST", "/api/inference/load", second, timeout = 1800)
    out["second_load"] = status
    out["second_detail"] = None if status == 200 else str(body)[:800]
    out["after_second"] = _ids(api)
    out["chats"] = {m: _chat(api, m) for m in out["after_second"] if isinstance(m, str)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    obs: dict = {"state": args.state}
    obs["npu"] = _npu_facts(args.checkout)

    def done() -> int:
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
        return 0

    if not (obs["npu"].get("detect") or {}).get("present"):
        obs["_skipped"] = ["no AMD NPU on this runner"]
        return done()

    home = os.environ.get("UNSLOTH_STUDIO_HOME")
    if not home:
        obs["_skipped"] = ["UNSLOTH_STUDIO_HOME unset"]
        return done()
    password = "amdci-" + secrets.token_hex(8)
    pw_file = Path(home) / "amd_ci_probe_password.txt"
    # --password only sets the first password: a later state's Studio refuses it.
    first_launch = not pw_file.exists()
    if first_launch:
        pw_file.write_text(password, encoding = "utf-8")
    else:
        password = pw_file.read_text(encoding = "utf-8").strip()
    port = _free_port()
    backend = args.checkout / "studio" / "backend"
    log_path = args.out.with_suffix(".studio.log")
    env = dict(os.environ, UNSLOTH_STUDIO_HOME = home, UNSLOTH_STUDIO_ENABLE_NPU = "1")
    with open(log_path, "w", encoding = "utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, str(backend / "run.py"), "--host", "127.0.0.1", "--port", str(port),
             "--api-only", *(["--password", password] if first_launch else [])],
            cwd = str(backend), env = env, stdout = log, stderr = subprocess.STDOUT,
        )
    api = Api(f"http://127.0.0.1:{port}")
    try:
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            if api.call("GET", "/api/health", timeout = 5)[0] == 200:
                break
            time.sleep(2)
        obs["studio_up"] = api.call("GET", "/api/health", timeout = 5)[0] == 200
        if not obs["studio_up"]:
            obs["studio_log_tail"] = log_path.read_text(encoding = "utf-8", errors = "replace")[-4000:]
            return done()
        status, body = api.call("POST", "/api/auth/login", {"username": "unsloth", "password": password})
        api.token = body.get("access_token") if isinstance(body, dict) else None
        obs["login"] = status
        obs["multi_model"] = api.call("PUT", "/api/settings/multi-model", {"mode": "always"})
        status, body = api.call("POST", "/api/npu/enable", timeout = 1800)
        obs["npu_enable"] = {"status": status, "body": str(body)[:1500]}
        if status != 200:
            return done()
        status, body = api.call("GET", "/api/npu/models", timeout = 600)
        models = body.get("models", []) if isinstance(body, dict) else []
        chat = [m for m in models if not {"embeddings", "transcription"} & set(m.get("labels") or [])]
        chat.sort(key = lambda m: (not m.get("downloaded"), m.get("size_gb") or 99))
        obs["npu_catalog"] = [(m.get("id"), m.get("size_gb"), m.get("downloaded")) for m in chat[:8]]
        if not chat:
            obs["npu_models_error"] = str(body)[:1500]
            return done()
        npu_id = chat[0]["id"]
        if not chat[0].get("downloaded"):
            obs["npu_download"] = api.call(
                "POST", f"/api/npu/models/{npu_id}/download", timeout = 3600, stream = True
            )
        npu_load = {"model_path": f"lemonade:{npu_id}", "max_seq_length": 2048, "alongside": True}
        gguf_load = {"model_path": GGUF[0], "gguf_variant": GGUF[1], "max_seq_length": 2048,
                     "alongside": True}
        obs["npu_model"] = npu_id
        obs["gguf_then_npu"] = _scenario(api, gguf_load, npu_load)
        obs["npu_then_gguf"] = _scenario(api, npu_load, gguf_load)
        _unload_all(api)
        return done()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout = 60)
        except subprocess.TimeoutExpired:
            proc.kill()
        obs.setdefault("studio_log_tail", log_path.read_text(encoding = "utf-8", errors = "replace")[-3000:])
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")


if __name__ == "__main__":
    sys.exit(main())
