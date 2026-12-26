"""The servers a scene connects to, started when first needed: "remote" is a second Unsloth, "vllm" a real vLLM on the processor."""
import json, os, platform, re, shutil, signal, subprocess, sys, time, urllib.error, urllib.request
STARTED, PROCS = {}, []
REMOTE = {"model_path": "unsloth/Qwen3.6-35B-A3B-GGUF", "gguf_variant": "UD-Q4_K_XL", "max_seq_length": 8192, "load_in_4bit": False}


def call(url, body=None, key=None, timeout=1800):
    r = urllib.request.Request(url, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})})
    try: return json.loads(urllib.request.urlopen(r, timeout=timeout).read() or b"null")
    except urllib.error.HTTPError as e: raise RuntimeError(f"{url}: {e.code} {e.read()[:500]!r}") from None


def up(url, p, log, seconds):
    for _ in range(seconds // 2):
        time.sleep(2)
        if p.poll() is not None: break
        try: urllib.request.urlopen(url, timeout=4); return
        except Exception: pass
    raise RuntimeError(f"{url} did not come up: " + open(log).read()[-2500:])


def spawn(cmd, log, **k):
    p = subprocess.Popen([str(c) for c in cmd], stdout=open(log, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, **k); PROCS.append(p); return p


def remote(home, venv, tree, out, here):
    src, own, log = out.parent / "remote_tree", out.parent / "remote_home", out / "remote_studio.log"
    ref = json.loads((here / "plan.json").read_text())["pairs"][0]["before"].partition("+")[0]
    subprocess.run(["git", "worktree", "add", "-f", "--detach", str(src), ref], cwd=tree, check=True); own.mkdir()
    server = next(p for d in (home, home.parent, os.path.expanduser("~/.unsloth")) for p in __import__("pathlib").Path(d).glob("**/llama-server") if p.is_file())
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "SCENE_RECORDED")}
    p = spawn([venv / "python", "run.py", "--port", "8101", "--api-only"], log, cwd=src / "studio/backend",
              env={**env, "UNSLOTH_STUDIO_HOME": str(own), "UNSLOTH_LLAMA_CPP_PATH": str(server.parent), "UNSLOTH_STUDIO_PASSWORD": "remote-pass-123", "PYTHONPATH": ""})
    b = "http://127.0.0.1:8101"; up(b + "/api/health", p, log, 300)
    t = call(b + "/api/auth/login", {"username": "unsloth", "password": "remote-pass-123"})
    if t.get("must_change_password"): t = call(b + "/api/auth/change-password", {"current_password": "remote-pass-123", "new_password": "remote-pass-456"}, t["access_token"])
    made = call(b + "/api/auth/api-keys", {"name": "other studio"}, t["access_token"]); key = made.get("key") or made.get("api_key")
    call(b + "/api/inference/load", REMOTE, t["access_token"])
    for _ in range(600):
        st = call(b + "/api/inference/status", None, t["access_token"])
        if st.get("active_model") and not st.get("loading"): break
        time.sleep(2)
    print("REMOTE", {k: st.get(k) for k in ("active_model", "gguf_variant", "context_length")}, "models", str(call(b + "/v1/models", None, key))[:400], flush=True)
    return {"url": b + "/v1", "key": key}


def vllm(home, venv, tree, out, here):
    v, log = out.parent / "vllm_env", out / "vllm.log"; new = float(platform.libc_ver()[1]) >= 2.39
    wheel = "https://github.com/vllm-project/vllm/releases/download/" + ("v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-manylinux_2_39_x86_64.whl" if new else "v0.20.2/vllm-0.20.2%2Bcpu-cp38-abi3-manylinux_2_35_x86_64.whl")
    uv = shutil.which("uv") or "uv"
    env = {k: w for k, w in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV")}
    subprocess.run([uv, "venv", "-q", "--python", "3.12", str(v)], check=True, env=env)
    subprocess.run([uv, "pip", "install", "-q", "--python", str(v / "bin/python"), wheel, "--extra-index-url", "https://download.pytorch.org/whl/cpu", "--index-strategy", "unsafe-best-match"], check=True, env=env)
    (out / "qwen36.jinja").write_text(json.loads((here / "templates.json").read_text())["qwen36"])
    p = spawn([v / "bin/vllm", "serve", "Qwen/Qwen3-0.6B", "--port", "8102", "--max-model-len", "8192", "--dtype", "bfloat16", "--enforce-eager", "--reasoning-parser", "qwen3", "--chat-template", out / "qwen36.jinja"], log,
              env={**env, "PATH": f"{v}/bin:{env['PATH']}", "VLLM_CPU_KVCACHE_SPACE": "4", "VLLM_CPU_OMP_THREADS_BIND": "nobind", "OMP_NUM_THREADS": "8", "HIP_VISIBLE_DEVICES": "-1"})
    up("http://127.0.0.1:8102/health", p, log, 900); print("VLLM", str(call("http://127.0.0.1:8102/v1/models"))[:300], flush=True)
    return {"url": "http://127.0.0.1:8102/v1", "key": ""}


def address(name, *where):
    if name not in STARTED: STARTED[name] = {"remote": remote, "vllm": vllm}[name](*where)
    if isinstance(STARTED[name], Exception): raise STARTED[name]
    return STARTED[name]


def stop():
    for p in PROCS:
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass
