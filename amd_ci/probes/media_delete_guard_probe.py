#!/usr/bin/env python3
"""Probe: a cold Studio server loads a tiny image, then a tiny video model as the first media use, renders and
unloads, while a second client keeps asking to delete that model and to clear the model cache."""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

KINDS = {"image": ("hf-internal-testing/tiny-stable-diffusion-xl-pipe", "sdxl", "images"),
         "video": ("hf-internal-testing/tiny-wan-pipe", "wan2.2-ti2v-5b", "video")}
PASSWORD = "Passw0rd-e2e-1"


def _stop(p) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        import signal
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()


def run_kind(backend: Path, kind: str) -> dict:
    import httpx
    from huggingface_hub import snapshot_download
    repo, family, media = KINDS[kind]
    out: dict = {"kind": kind}
    home = Path(tempfile.mkdtemp(prefix=f"guard_{kind}_", dir=os.environ.get("RUNNER_TEMP")))
    hub = home / "hf" / "hub"
    snap = snapshot_download(repo, cache_dir=str(hub))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(home), "HF_HOME": str(home / "hf"), "HF_HUB_CACHE": str(hub),
           "HF_XET_CACHE": str(home / "hf" / "xet"), "XDG_CACHE_HOME": str(home / "xdg"),
           "UNSLOTH_STUDIO_PASSWORD": PASSWORD, "UNSLOTH_DIFFUSION_ENGINE": "diffusers", "PYTHONIOENCODING": "utf-8"}
    log_path = home / "server.log"
    log = open(log_path, "w", encoding="utf-8")
    p = subprocess.Popen([sys.executable, "run.py", "--host", "127.0.0.1", "--port", str(port), "--api-only"],
                         cwd=backend, env=env, stdout=log, stderr=log, start_new_session=os.name != "nt")
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(360):
            if p.poll() is not None:
                break
            try:
                if httpx.get(base + "/api/liveness", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.5)
        r = httpx.post(base + "/api/auth/login", json={"username": "unsloth", "password": PASSWORD}, timeout=60)
        r.raise_for_status()
        head = {"Authorization": f"Bearer {r.json()['access_token']}"}

        def client():
            return httpx.Client(base_url=base, headers=head, timeout=300)

        a, x = client(), f"/api/inference/{media}"
        out["cold"] = [a.get(f"/api/inference/{m}/status").json().get("loaded") for m in ("images", "video")]
        phase, stop = ["loading"], threading.Event()
        seen: dict = collections.defaultdict(collections.Counter)
        clears: dict = collections.defaultdict(collections.Counter)

        def short(resp) -> str:
            try:
                body = resp.json()
                body = body.get("detail", body)
            except Exception:  # noqa: BLE001
                body = resp.text
            return f"{resp.status_code} {str(body)[:400]}"

        def deleter():
            c = client()
            while not stop.is_set():
                ph = phase[0]
                resp = c.request("DELETE", "/api/models/delete-cached", json={"repo_id": repo})
                seen[ph if ph == phase[0] else f"{ph}>{phase[0]}"][short(resp)] += 1
                time.sleep(0.02)

        def clearer():
            c = client()
            while not stop.is_set():
                ph = phase[0]
                try:
                    resp = c.post("/api/settings/caches/purge", json={"keys": ["hf_hub"]})
                    clears[ph if ph == phase[0] else f"{ph}>{phase[0]}"][short(resp)[:160]] += 1
                except httpx.HTTPError as e:
                    clears[ph][type(e).__name__] += 1
                time.sleep(0.05)

        r = a.post(x + "/load", json={"model_path": snap, "model_kind": "pipeline", "family_override": family,
                                      "speed_mode": "off", "memory_mode": "fast", "transformer_quant": "none",
                                      "local_files_only": True})
        out["load"] = short(r) if r.status_code != 200 else "200"
        threads = [threading.Thread(target=f, daemon=True) for f in (deleter, clearer, clearer, clearer)]
        for t in threads:
            t.start()
        t0, prog = time.time(), {}
        while time.time() - t0 < 400:
            prog = a.get(x + "/load-progress").json()
            if prog.get("phase") in ("ready", "error", None):
                break
            time.sleep(0.05)
        out["load_end"], out["load_error"] = prog.get("phase"), str(prog.get("error"))[:200]
        out["load_s"] = round(time.time() - t0, 1)
        st = a.get(x + "/status").json()
        out["loaded"], out["device"] = st.get("loaded"), st.get("device")
        if st.get("loaded"):
            phase[0] = "loaded"
            time.sleep(1)
            if kind == "image":
                phase[0] = "generating"
                size, steps = (1024, 20) if str(out["device"]).startswith("cuda") else (256, 2)
                g = a.post(x + "/generate", json={"prompt": "a cat", "width": size, "height": size, "steps": steps,
                                                  "guidance": 1.0})
                out["generate"] = short(g) if g.status_code != 200 else "200"
                phase[0] = "loaded"
                time.sleep(0.3)
            phase[0] = "unloading"
            out["unload"] = a.post(x + "/unload", json={}).status_code
        phase[0] = "unloaded"
        time.sleep(2)
        stop.set()
        for t in threads:
            t.join(60)
        out["files_left"] = (hub / ("models--" + repo.replace("/", "--"))).is_dir()
        out["delete"] = {k: dict(v) for k, v in seen.items()}
        out["clears"] = {k: dict(v) for k, v in clears.items()}
        out["clear_refused"] = sum("Refusing to purge the hf_hub" in line
                                   for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines())
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:400]
        out["server_tail"] = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
    finally:
        _stop(p)
        log.close()
        shutil.rmtree(home, ignore_errors=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--subdir", default="studio/backend")
    args = ap.parse_args()
    backend = args.checkout / args.subdir
    code = "import sys; sys.path.insert(0, '.'); import torch; print(torch.version.hip, torch.cuda.is_available())"
    gpu = subprocess.run([sys.executable, "-c", code], cwd=backend, capture_output=True, text=True).stdout.strip()
    obs = {"state": args.state, "gpu": gpu.splitlines()[-1] if gpu else "", "runs": {}}
    sys.path.insert(0, str(backend))
    import core.inference.gpu_arbiter  # noqa: F401 - shows the audit which tree this state tests
    for kind in KINDS:
        obs["runs"][kind] = run_kind(backend, kind)
        print(json.dumps(obs["runs"][kind])[:3000], flush=True)
    args.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
