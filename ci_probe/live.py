"""A real Studio chat: GGUF model, tool calls near the context limit, sampling the backend's thread count."""
import json, os, re, subprocess, sys, threading, time, urllib.error, urllib.request
import psutil
PORT = "8893"; B = "http://127.0.0.1:" + PORT; M = "unsloth/gemma-4-E2B-it-GGUF"; N = 14
home = os.path.abspath("studio-home"); log = open("backend.log", "w", encoding="utf-8")
env = dict(os.environ, UNSLOTH_STUDIO_HOME=home, RAG_EMBED_BACKEND="st", RAG_EMBED_DEVICE="cpu")
proc = subprocess.Popen([sys.executable, "studio/backend/run.py", "--host", "127.0.0.1", "--port", PORT, "--api-only"], stdout=log, stderr=subprocess.STDOUT, env=env)
def req(p, d=None, tok=None, m=None, raw=False):
    h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + tok} if tok else {})}
    try: x = urllib.request.urlopen(urllib.request.Request(B + p, data=None if d is None else json.dumps(d).encode(), method=m, headers=h), timeout=1200)
    except urllib.error.HTTPError as e: print(p, e.code, e.read()[:800]); raise
    return x if raw else json.loads(x.read() or b"null")
def text(): return open("backend.log", encoding="utf-8", errors="replace").read()
def fail():
    print(text()[-6000:]); proc.kill(); sys.exit(1)
for _ in range(240):
    if proc.poll() is not None: fail()
    try: urllib.request.urlopen(B + "/api/health", timeout=2); break
    except urllib.error.HTTPError: break
    except OSError: time.sleep(1)
pw = open(home + "/auth/.bootstrap_password").read().strip()
a = req("/api/auth/login", {"username": "unsloth", "password": pw})["access_token"]
t = req("/api/auth/change-password", {"current_password": pw, "new_password": "ci-probe-pass-1"}, a).get("access_token") or a
try: r = req("/api/inference/load", {"model_path": M, "gguf_variant": "Q4_K_M", "max_seq_length": 8192}, t)
except Exception: fail()
print("loaded", r.get("status"), r.get("context_length"), "tools", r.get("supports_tools"), flush=True)
tid = "probe"; now = int(time.time() * 1000)
req("/api/chat/threads", {"id": tid, "title": "t", "modelType": "base", "modelId": M, "createdAt": now}, t)
msgs = []
for i in range(16):
    msgs += [{"role": "user", "content": f"Note {i}: " + " ".join(f"item{i}-{j} costs {j*7+i}" for j in range(60))}, {"role": "assistant", "content": f"Saved note {i}."}]
msgs.append({"role": "user", "content": f"Use the python tool {N} times, one call at a time, waiting for each result. Call k must run exactly: print([k*1000+i for i in range(60)])  (replace k with 1..{N}). After call {N} say done."})
par = None
for i, m in enumerate(msgs):
    x = f"{tid}-{i}"
    req(f"/api/chat/threads/{tid}/messages/{x}", {"id": x, "threadId": tid, "parentId": par, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": now + i}, t, "PUT"); par = x
ps = [q for q in [psutil.Process(proc.pid), *psutil.Process(proc.pid).children(recursive=True)] if "python" in q.name().lower()]
backend = max(ps, key=lambda q: q.memory_info().rss)
def calls(): return len(re.findall(r"execute_tool: name=python", text()))
def stat(): return f"threads {backend.num_threads()} private MB {backend.memory_info().private >> 20}"
print("RESULT before chat:", stat(), flush=True)
stop = threading.Event()
def watch():
    last = -1
    while not stop.wait(0.5):
        c = calls()
        if c != last: print(f"RESULT tool calls {c}: {stat()}", flush=True); last = c
w = threading.Thread(target=watch); w.start(); s = time.time()
try:
    r = req("/v1/chat/completions", {"model": M, "messages": msgs, "stream": True, "enable_tools": True, "enabled_tools": ["python"], "permission_mode": "full", "session_id": tid, "thread_id": tid, "max_tool_calls_per_message": N + 2, "temperature": 0, "max_tokens": 600, "context_overflow": "truncate_oldest"}, t, raw=True)
    for l in r:
        if b'"error"' in l[:60]: print(l[:500])
        if time.time() - s > 1500: print("cut at 1500 s"); break
finally:
    stop.set(); w.join()
time.sleep(5)
print("RESULT after chat:", calls(), "tool calls,", stat(), "chat s", round(time.time() - s - 5), flush=True)
for q in psutil.Process(proc.pid).children(recursive=True): q.kill()
proc.kill()
