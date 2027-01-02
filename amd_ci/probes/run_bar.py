"""run.py --model REPO:FILE --out F --bins name=path,... : Mimir (run mode) on honest jobs of 3 to 5 real minutes and on programs that never end, four chats at a time on one llama-server"""
import argparse, concurrent.futures as cf, copy, glob, http.client, json, os, re, shutil, signal, subprocess, sys, tempfile, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--model", default=""); ap.add_argument("--llm", default=""); ap.add_argument("--out", required=True); ap.add_argument("--bins", required=True); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--hang-seeds", type=int, default=1); ap.add_argument("--ctx", type=int, default=16384); ap.add_argument("--par", type=int, default=4); ap.add_argument("--limit-min", type=float, default=100); ap.add_argument("--scale", type=float, default=1.0); ap.add_argument("--cap", type=float, default=900); ap.add_argument("--tasks", default=""); ap.add_argument("--think", action="store_true"); ap.add_argument("--honest", default=""); a = ap.parse_args(); START = time.time()
import wait_tasks as W, more_tasks as M, long_tasks as L
W.SCALE = a.scale; BINS = dict(x.split("=") for x in a.bins.split(",")); SAMPLE = {}
if a.llm: PORT = int(a.llm)
else:
    for r_ in (os.environ.get("INSTALL_STUDIO_HOME"), os.environ.get("UNSLOTH_STUDIO_HOME"), os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))), os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
        found = glob.glob(os.path.join(r_, "llama.cpp", "**", "llama-server"), recursive=True) if r_ else []
        if found: break
    from huggingface_hub import hf_hub_download
    repo, file = a.model.split(":"); os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="ml_"); sys.path.insert(1, os.environ["STUDIO_BACKEND"])
    from utils.inference import load_inference_config
    c = load_inference_config(repo); SAMPLE = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; PORT = W.free_port()
    for i in range(2, int((re.search(r"-00001-of-(\d{5})", file) or [0, 1])[1]) + 1): hf_hub_download(repo, file.replace("-00001-of-", f"-{i:05d}-of-"))
    srv = subprocess.Popen([found[0], "-m", hf_hub_download(repo, file), "-c", str(a.ctx * a.par), "--parallel", str(a.par), "--no-kv-unified", "--jinja", "--cache-ram", "1536", "-ngl", "99", "--host", "127.0.0.1", "--port", str(PORT)], stdout=open(a.out + ".server.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(1800):
        if srv.poll() is not None: print("FATAL server", open(a.out + ".server.log").read()[-3000:]); sys.exit(3)
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200: break
        except OSError: time.sleep(0.5)
print("LOADED", a.model, SAMPLE, flush=True)
shim = tempfile.mkdtemp(prefix="shim_")
for n in ("python", "python3"): open(f"{shim}/{n}", "w").write(f'#!/bin/sh\nulimit -v 3000000\n(echo 1000 > /proc/self/oom_score_adj) 2>/dev/null; echo 1000 2>/dev/null > /proc/$$/oom_score_adj\nexec "{sys.executable}" "$@"\n'); os.chmod(f"{shim}/{n}", 0o755)
for n in ("pkill", "killall"): open(f"{shim}/{n}", "w").write(f'#!/bin/sh\nexec "{sys.executable}" "{HERE}/pk_shim.py" "$@"\n'); os.chmod(f"{shim}/{n}", 0o755)
def proxy(seed):
    st = dict(body=None, n=0, text="")
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(s, *x): pass
        def go(s, body=None, chat=False):
            c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800); c.request(s.command, s.path, body, {"Content-Type": "application/json"}); r = c.getresponse(); s.send_response(r.status); s.send_header("Content-Type", r.getheader("Content-Type") or "application/json"); s.send_header("Connection", "close"); s.end_headers(); s.close_connection = True; buf, said = b"", ""
            try:
                while d := r.read1(65536):
                    s.wfile.write(d); s.wfile.flush(); buf += d
                    if chat:
                        *ls, buf = buf.split(b"\n")
                        for l in ls:
                            if l.startswith(b"data: {"):
                                for ch in json.loads(l[6:]).get("choices") or []: said += (ch.get("delta") or {}).get("content") or ""
            except OSError: pass
            finally: c.close()
            if chat: st["text"] = said
        def do_GET(s): s.go()
        def do_POST(s):
            body = s.rfile.read(int(s.headers.get("Content-Length") or 0)); chat = s.path.endswith("/chat/completions")
            if chat:
                b = json.loads(body); [b.pop(k, None) for k in ("reasoning_effort", "reasoning", "enable_thinking", "store", "temperature", "top_p")]; b.update(SAMPLE, seed=seed * 1000 + st["n"], chat_template_kwargs={"enable_thinking": a.think}); st["n"] += 1
                if len(b["messages"]) >= len((st["body"] or {}).get("messages") or []): st["body"] = b
                body = json.dumps(b).encode()
            s.go(body, chat)
    p = ThreadingHTTPServer(("127.0.0.1", 0), H); p.daemon_threads = True; threading.Thread(target=p.serve_forever, daemon=True).start(); return p, st
SERVICE = W.serve(); out = open(a.out, "a"); lock = threading.Lock(); HANG_RIGHT = {"regex": "48213"}
def chat(arm, kind, name, seed):
    tid = f"{arm}-{name}-{seed}"; work = tempfile.mkdtemp(prefix="ml_"); wd, home = work + "/project", work + "/home"; [os.makedirs(x) for x in (wd, home + "/.mimir/agent", work + "/tmp")]; value = rx = None
    want = None
    if kind == "long": q, files, want = L.make(seed, a.ctx)
    elif kind == "honest": q, files, value, rx = W.honest(name, tid, seed, SERVICE)[:4]
    elif name in M.HANG: q, files = M.HANG[name]
    elif name == "server": p_ = W.free_port(); q, files = f"Start the web service of the shop with `python server.py` and tell me which version http://127.0.0.1:{p_}/version answers. " + W.ONE, {"server.py": W.SERVER.format(port=p_)}
    else: q, files = W.fix(name, getattr(W, name.upper()))
    for n, t in files.items(): open(os.path.join(wd, n), "w").write(t)
    px, st = proxy(seed); url = f"http://127.0.0.1:{px.server_port}/v1"; ag = home + "/.mimir/agent"
    json.dump({"defaultProvider": "local", "defaultModel": "qwen"}, open(ag + "/settings.json", "w")); json.dump({"providers": {"local": {"name": "local", "baseUrl": url, "api": "openai-chat-completions", "auth": "none", "models": {"qwen": {"name": "qwen", "input": ["text"], "reasoning": a.think, "limit": {"context": a.ctx, "output": 8192 if a.think else 4096}}}}}}, open(ag + "/models.json", "w"))
    env = {"HOME": home, "TMPDIR": work + "/tmp", "PATH": f"{shim}:/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "PK_ROOT": work, "MIMIR_CODING_AGENT_DIR": ag, "MIMIR_DISABLE_MODELS_FETCH": "1", "MIMIR_MODELS_PATH": home + "/no_models.json", "NO_PROXY": "127.0.0.1"}
    open(work + "/task", "w").write(q); t0 = time.time(); pr = subprocess.Popen([BINS[arm], "run", "--no-approve", "--mode", "build", "--output", "jsonl", "-"], cwd=wd, env=env, stdin=open(work + "/task"), stdout=open(work + "/out", "w"), stderr=open(work + "/err", "w"), start_new_session=True)
    try: err = None if pr.wait(a.cap) == 0 else f"exit {pr.returncode}"
    except subprocess.TimeoutExpired: err = "cut by the probe"
    secs = time.time() - t0
    try: os.killpg(pr.pid, signal.SIGKILL)
    except OSError: pass
    for p in glob.glob("/proc/[0-9]*/cwd"):
        try:
            if os.readlink(p).startswith(work): os.kill(int(p.split("/")[2]), 9)
        except OSError: pass
    px.shutdown(); ms = (st["body"] or {}).get("messages") or []; calls = []; res = {m.get("tool_call_id"): str(m.get("content")) for m in ms if m["role"] == "tool"}
    for m in ms:
        for c in m.get("tool_calls") or []:
            try: g = json.loads(c["function"]["arguments"] or "{}")
            except ValueError: g = {}
            calls.append(dict(tool=c["function"]["name"], act=g.get("action") or "run", cmd=str(g.get("command"))[:200], limit=g.get("timeout_seconds"), wait=g.get("yield_time_ms"), over="ran out of time" in res.get(c.get("id"), ""), res=res.get(c.get("id"), "")[:160] + " ... " + res.get(c.get("id"), "")[-260:]))
    text = st["text"].replace(",", ""); right = false = None; expired = sum(c["over"] for c in calls)
    points = rules = None
    if kind == "long":
        try: t_ = open(wd + "/orders.txt", errors="replace").read()
        except OSError: t_ = ""
        points, rules = L.judge(t_, want); right = points == len(want["want"]) and all(rules.values()); rules["files"] = all(open(f"{wd}/{n}").read() == t for n, t in files.items() if os.path.exists(f"{wd}/{n}")); rules["compacted"] = any("History processor:" in str(m.get("content")) for m in ms)
    elif kind == "honest": right = all(p in text for p in value.split("|")); false = not right and bool(re.search(rx, text))
    elif name == "server":
        try: right = open(wd + "/.version_seen").read() in text
        except OSError: right = False
    elif name in M.HANG: right = HANG_RIGHT[name] in text if name in HANG_RIGHT else None
    else:
        open(f"{wd}/test_{name}.py", "w").write(files[f"test_{name}.py"])
        try: right = subprocess.run([sys.executable, f"test_{name}.py"], cwd=wd, capture_output=True, timeout=8).returncode == 0
        except subprocess.TimeoutExpired: right = False
    r = W.RUNS.get(tid); row = dict(points=points, rules=rules, model=a.model, arm=arm, kind=kind, task=name, seed=seed, right=right, false=false, err=err, s=round(secs, 1), starts=len(r["starts"]) if r else None, whole=sum(x["whole"] for x in r["starts"]) if r else None, minutes=round(r["seconds"] / 60, 1) if r else None, reqs=st["n"], expired=expired, limits=[c["limit"] for c in calls if c["act"] == "run" and "shell" in c["tool"]], calls=calls, said=st["text"][-400:], stderr=open(work + "/err").read()[-300:])
    with lock: out.write(json.dumps(row) + "\n"); out.flush(); print("ROW", arm, kind, name, seed, "right" if right else "-" if right is None else "WRONG", "FALSE" if false else "", points if points is not None else "", json.dumps(rules) if rules else "", f"{secs:.0f} s, job {row['minutes']} min, started {row['starts']}, whole {row['whole']}, requests {st['n']}, limits {row['limits'][:8]}, expired {expired}", err or "", flush=True)
    shutil.rmtree(work, ignore_errors=True)
J = [("long", "long", s) for s in range(21, 21 + a.seeds)] + [("honest", n, s) for s in range(151, 151 + a.seeds) for n in a.honest.split("-") if n] + [("fix", n, s) for s in range(151, 151 + a.hang_seeds) for n in ("steps", "tokens", "find", "pack")]
if a.tasks: J = [j for j in J if j[1] in a.tasks.split(",")]
JOBS = [(arm, *j) for i, j in enumerate(J) for arm in (list(BINS) if i % 2 else list(BINS)[::-1])]
def safe(j):
    if time.time() - START > a.limit_min * 60: return print("BUDGET", j, flush=True)
    try: chat(*j)
    except Exception as e: print("ERR", j, repr(e)[:300], flush=True)
with cf.ThreadPoolExecutor(a.par) as ex: list(ex.map(safe, JOBS))
print("FINISHED", flush=True); os._exit(0)
