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
    uv = shutil.which("uv")
    if not uv:  # not on the path of every runner
        subprocess.run([str(venv / "python"), "-m", "pip", "install", "-q", "--target", str(out.parent / "uv"), "uv"], check=True); uv = str(out.parent / "uv/bin/uv")
    env = {k: w for k, w in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV")}
    subprocess.run([uv, "venv", "-q", "--python", "3.12", str(v)], check=True, env=env)
    subprocess.run([uv, "pip", "install", "-q", "--python", str(v / "bin/python"), wheel, "--extra-index-url", "https://download.pytorch.org/whl/cpu", "--index-strategy", "unsafe-best-match"], check=True, env=env)
    (out / "qwen36.jinja").write_text(json.loads((here / "templates.json").read_text())["qwen36"])
    SERVE["cmd"] = ([v / "bin/vllm", "serve", "Qwen/Qwen3-0.6B", "--port", "8102", "--max-model-len", "8192", "--dtype", "bfloat16", "--enforce-eager", "--reasoning-parser", "qwen3", "--chat-template", out / "qwen36.jinja"], log)
    SERVE["env"] = {**env, "PATH": f"{v}/bin:{env['PATH']}", "VLLM_CPU_KVCACHE_SPACE": "4", "VLLM_CPU_OMP_THREADS_BIND": "nobind", "OMP_NUM_THREADS": "8", "HIP_VISIBLE_DEVICES": "-1"}
    serve(); listen(8103, 8102, out / "vllm_requests.jsonl"); print("VLLM", str(call("http://127.0.0.1:8102/v1/models"))[:300], flush=True)
    return {"url": "http://127.0.0.1:8103/v1", "key": ""}


SERVE = {}


def serve():
    """vLLM, or a new one in its place."""
    if SERVE.get("p"):
        os.killpg(SERVE["p"].pid, signal.SIGTERM); SERVE["p"].wait(90); time.sleep(5)
    SERVE["p"] = spawn(*SERVE["cmd"], env=SERVE["env"]); up("http://127.0.0.1:8102/health", SERVE["p"], SERVE["cmd"][1], 900); SERVE["used"] = 0


def listen(port, to, log):
    """Hands every request on and writes down when it came, when the first bytes of the answer came back and when the answer ended."""
    import http.client, http.server, threading

    class Pass(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def go(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0)); row = {"at": time.time(), "path": self.path}
            try:
                q = json.loads(body); row.update(stream=q.get("stream"), max_tokens=q.get("max_tokens"), controls=q.get("chat_template_kwargs"), messages=[[m["role"], len(str(m.get("reasoning_content") or m.get("reasoning") or ""))] for m in q.get("messages", [])])
            except ValueError: pass
            c = http.client.HTTPConnection("127.0.0.1", to, timeout=1800)
            try:
                c.request(self.command, self.path, body, {k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "accept-encoding")}); r = c.getresponse(); row["status"] = r.status
                self.send_response(r.status); self.send_header("Content-Type", r.getheader("Content-Type") or "application/json"); self.send_header("Connection", "close"); self.end_headers()
                while chunk := r.read1(65536):
                    row.setdefault("first_bytes", time.time()); self.wfile.write(chunk); self.wfile.flush()
                    if "first_words" not in row and (b'"content":"' in chunk.replace(b'": "', b'":"').replace(b'"content":""', b"") or b'"reasoning' in chunk): row["first_words"] = time.time()
            except Exception as e: row["error"] = repr(e)[:200]
            finally: c.close(); row["end"] = time.time(); open(log, "a").write(json.dumps(row) + "\n")
        do_GET = do_POST = go
    threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", port), Pass).serve_forever, daemon=True).start()


CMD = "echo hello > note.txt && cat note.txt"
WHOLE = f"<tool_call>\n<function=terminal>\n<parameter=command>\n{CMD}\n</parameter>\n</function>\n</tool_call>"
SCRAP = WHOLE.replace("</parameter>\n", "</parameter>\n question>\n</parameter>\n")
LOST = WHOLE.replace("<parameter=command>\n", "")


def scripted_reply(messages):
    """What the scripted model says: a damaged call, the call whole when it is asked once more, and after a tool ran one sentence with its output."""
    text = lambda m: m["content"] if isinstance(m.get("content"), str) else " ".join(p.get("text") or "" for p in m.get("content") or [] if isinstance(p, dict))
    if messages[-1]["role"] == "tool":  # the output alone, without the note Studio adds for the model after an error
        return "The terminal returned: `` " + " ".join(text(messages[-1]).split("\n\nThe tool call encountered an issue")[0].split()) + " ``"
    if any(m["role"] == "assistant" for m in messages) and "tags were damaged" in text(messages[-1]): return WHOLE
    return LOST if any("what is in it" in text(m) for m in messages if m["role"] == "user") else SCRAP


def scripted(home, venv, tree, out, here):
    import http.server, threading

    class Model(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def send(self, body, kind="application/json", status=200):
            self.send_response(status); self.send_header("Content-Type", kind); self.send_header("Connection", "close"); self.end_headers(); self.wfile.write(body.encode()); self.wfile.flush()

        def do_GET(self):
            if self.path.split("?")[0].endswith("/models"): return self.send(json.dumps({"object": "list", "data": [{"id": "scripted-model", "object": "model", "created": 1, "owned_by": "test"}]}))
            self.send("{}", status=404)

        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"); m = q.get("messages") or []
            if not self.path.endswith("/chat/completions") or not m: return self.send("{}", status=404)
            say = scripted_reply(m); n = len(say) // 4
            open(out / "scripted.jsonl", "a").write(json.dumps({"at": time.time(), "stream": q.get("stream"), "tools": [(t.get("function") or {}).get("name") for t in q.get("tools") or []], "last": m[-1], "said": say}, ensure_ascii=False) + "\n")
            top = {"id": "chatcmpl-scripted", "created": int(time.time()), "model": "scripted-model"}; use = {"prompt_tokens": 100, "completion_tokens": n, "total_tokens": 100 + n}
            if not q.get("stream"): return self.send(json.dumps({**top, "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": say}, "finish_reason": "stop"}], "usage": use}))
            ev = lambda delta, end=None: "data: " + json.dumps({**top, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": end}]}) + "\n\n"
            self.send(ev({"role": "assistant", "content": ""}), "text/event-stream")
            for i in range(0, len(say), 6): self.wfile.write(ev({"content": say[i:i + 6]}).encode()); self.wfile.flush(); time.sleep(0.02)
            self.wfile.write((ev({}, "stop") + "data: " + json.dumps({**top, "object": "chat.completion.chunk", "choices": [], "usage": use}) + "\n\ndata: [DONE]\n\n").encode())
    threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", 8104), Model).serve_forever, daemon=True).start()
    return {"url": "http://127.0.0.1:8104/v1", "key": ""}


def address(name, *where, cold=False):
    if name not in STARTED: STARTED[name] = {"remote": remote, "vllm": vllm, "scripted": scripted}[name](*where)
    if isinstance(STARTED[name], Exception): raise STARTED[name]
    if name == "vllm":  # its first request after the start takes more than a minute on a processor
        if cold and SERVE["used"]: serve()
        if not cold:
            t = time.time(); call("http://127.0.0.1:8102/v1/chat/completions", {"model": "Qwen/Qwen3-0.6B", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4}, timeout=600)
            print("VLLM warm request took", round(time.time() - t, 1), "s", flush=True)
        SERVE["used"] += 1
    return STARTED[name]


def stop():
    for p in PROCS:
        try: os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError: pass
