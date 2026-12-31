"""num_run.py --model REPO:FILE --out F --mimir BIN: Mimir on small repairs in real library modules; between Mimir and the model a proxy leaves the line numbers of file reads as they are (all), keeps every tenth (ten) or takes them out (none)"""
import argparse, concurrent.futures as cf, glob, http.client, json, os, re, shutil, signal, socket, subprocess, sys, tempfile, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import mtasks
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--model", required=True); A("--out", required=True); A("--mimir", required=True); A("--seeds", type=int, default=3); A("--ctx", type=int, default=16384); A("--par", type=int, default=4); A("--think", type=int, default=0); A("--arms", default="all,ten,none"); A("--cap", type=float, default=600); A("--limit-min", type=float, default=150); A("--llm", type=int, default=0); A("--tasks", default=""); a = ap.parse_args(); START = time.time()
MOD = json.load(open(HERE + "/modules.json")); BAD = {"wrap": "if cur_len + l < width:", "heap": "if rightpos < endpos and heap[childpos] < heap[rightpos]:", "stats": "return (data[i] + data[i]) / 2", "diff": "return 1.0 * matches / length", "cal": "year % 1000 == 0)", "frac": "t = na * (db // g) - nb * g", "conf": "return bool(value)", "rows": "for key in self.fieldnames[:lr]:", "order": "if successor_info.npredecessors == 1:", "short": "j = max(0, self.maxstring-i)"}
def place(name):
    """the lines a right answer names: the mistake (spot), or the start of a function past the middle of the file (line)"""
    kind, key = name.split("_"); L = MOD[key]["src"].split("\n")
    if kind == "spot": return None, [i for i, l in enumerate(L, 1) if BAD[key] in l]
    d = [(i, l.strip()) for i, l in enumerate(L, 1) if re.match(r"\s*def \w+\(", l) and sum(x.strip() == l.strip() for x in L) == 1]; i, l = min(d, key=lambda x: abs(x[0] - 0.62 * len(L))); return l, [i]
SMALL = ["flag", "rename", "ini", "hop"]
def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p
SAMPLE, PORT = {}, a.llm
if not PORT:
    for r_ in (os.environ.get("INSTALL_STUDIO_HOME"), os.environ.get("UNSLOTH_STUDIO_HOME"), os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))), os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
        found = glob.glob(os.path.join(r_, "llama.cpp", "**", "llama-server"), recursive=True) if r_ else []
        if found: break
    from huggingface_hub import hf_hub_download
    repo, file = a.model.split(":"); os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="nm_"); sys.path.insert(1, os.environ["STUDIO_BACKEND"])
    from utils.inference import load_inference_config
    c = load_inference_config(repo); SAMPLE = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; PORT = free_port(); path = hf_hub_download(repo, file)
    for i in range(2, int((re.search(r"-00001-of-(\d{5})", file) or [0, 1])[1]) + 1): hf_hub_download(repo, file.replace("-00001-of-", f"-{i:05d}-of-"))
    srv = subprocess.Popen([found[0], "-m", path, "-c", str(a.ctx * a.par), "--parallel", str(a.par), "--no-kv-unified", "--jinja", "--cache-ram", "1536", "-ngl", "99", "--host", "127.0.0.1", "--port", str(PORT)], stdout=open(a.out + ".server.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(1200):
        if srv.poll() is not None: print("FATAL server", open(a.out + ".server.log").read()[-3000:]); sys.exit(3)
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200: break
        except OSError: time.sleep(0.5)
print("LOADED", a.model, SAMPLE, "window", a.ctx, "thinking", a.think, flush=True)
ROW = re.compile(r"^(\d{1,9})\t"); SAYS = "Read text files as numbered rows, `N<TAB>line`; the number and tab are not file content."
NEW = {"ten": "Read text files. The first row and every tenth row start with their line number and a tab, which are not file content; the rows between them have no number.", "none": "Read text files. The heading names the lines shown; the rows have no numbers."}
def rows(text, arm):
    out, before = [], None
    for l in text.split("\n"):
        m = ROW.match(l)
        if m:
            n = int(m[1]); keep = arm == "ten" and (n % 10 == 0 or before != n - 1); before = n; l = l if keep else l[m.end():]
        else: before = None
        out.append(l)
    return "\n".join(out)
LEAN = [re.compile(r"(?s)\n*### SKILLS\n.*?(?=\n### |\Z)"), re.compile(r"\n7\. For a task with several steps, publish a short plan with `update_status`[^\n]*"), re.compile(r"If additional work already remains and this non-trivial task has no stable work-status snapshot[^\n]*\n?")]
def lean(b, arm, st):
    """without the skills that are not there (skills), and also without the status plan (lean)"""
    gone = {"read_skill"} | ({"update_status"} if arm != "skills" else set()); n = len(b.get("tools") or []); b["tools"] = [t for t in b.get("tools") or [] if t["function"]["name"] not in gone]; st["told"] = st["told"] or len(b["tools"]) < n
    for m in b["messages"]:
        if m["role"] in ("system", "user", "tool") and isinstance(m.get("content"), str):
            for x in LEAN[:1] if arm == "skills" else LEAN:
                m["content"], k = x.subn("", m["content"]); st["changed"] += k
def change(b, arm, st):
    if arm == "all": return
    if arm in ("lean", "skills", "leannone"): lean(b, arm, st)
    if arm in ("lean", "skills"): return
    arm = "none" if arm == "leannone" else arm
    for t in b.get("tools") or []:
        d = t["function"].get("description") or ""
        if SAYS in d: t["function"]["description"] = d.replace(SAYS, NEW[arm]); st["told"] = True
    names = {c["id"]: c["function"]["name"] for m in b["messages"] for c in m.get("tool_calls") or []}
    for m in b["messages"]:
        if m["role"] == "system" and isinstance(m.get("content"), str) and SAYS in m["content"]: m["content"] = m["content"].replace(SAYS, NEW[arm]); st["told"] = True
        if m["role"] == "tool" and names.get(m.get("tool_call_id")) == "read_file" and isinstance(m.get("content"), str): m["content"] = rows(m["content"], arm); st["changed"] += 1
def proxy(seed, arm):
    st = dict(body=None, first=0, n=0, text="", new=0, cached=0, wrote=0, top=0, told=False, changed=0)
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
                                e = json.loads(l[6:]); t = e.get("timings"); u = e.get("usage")
                                if t and e.get("choices") and not e["choices"][0].get("finish_reason") and not u: t = None
                                if t: st["last"] = t
                                if u and not st["first"]: st["first"] = u.get("prompt_tokens") or 0
                                if u: st["top"] = max(st["top"], u.get("prompt_tokens") or 0); st["wrote"] += u.get("completion_tokens") or 0
                                for ch in e.get("choices") or []: said += (ch.get("delta") or {}).get("content") or ""
            except OSError: pass
            finally: c.close()
            if chat: st["text"] = said; t = st.pop("last", None) or {}; st["new"] += t.get("prompt_n") or 0; st["cached"] += t.get("cache_n") or 0
        def do_GET(s): s.go()
        def do_POST(s):
            body = s.rfile.read(int(s.headers.get("Content-Length") or 0)); chat = s.path.endswith("/chat/completions")
            if chat:
                b = json.loads(body); [b.pop(k, None) for k in ("reasoning_effort", "reasoning", "enable_thinking", "store", "temperature", "top_p")]; b.update(SAMPLE, seed=seed * 1000 + st["n"], chat_template_kwargs={"enable_thinking": bool(a.think)}); b.setdefault("stream_options", {})["include_usage"] = True; st["n"] += 1; change(b, arm, st)
                if len(b["messages"]) >= len((st["body"] or {}).get("messages") or []): st["body"] = b
                body = json.dumps(b).encode()
            s.go(body, chat)
    p = ThreadingHTTPServer(("127.0.0.1", 0), H); p.daemon_threads = True; threading.Thread(target=p.serve_forever, daemon=True).start(); return p, st
out = open(a.out, "a"); lock = threading.Lock(); shim = tempfile.mkdtemp(prefix="shim_")
for n in ("python", "python3"): open(f"{shim}/{n}", "w").write(f'#!/bin/sh\nulimit -v 4000000\nexec "{sys.executable}" "$@"\n'); os.chmod(f"{shim}/{n}", 0o755)
def chat(arm, name, seed):
    work = tempfile.mkdtemp(prefix="nm_"); wd, home = work + "/project", work + "/home"; [os.makedirs(x) for x in (wd, home + "/.mimir/agent", work + "/tmp")]; ag = home + "/.mimir/agent"
    if name in MOD: t = MOD[name]; n = t["name"]; open(f"{wd}/{n}.py", "w").write(t["src"]); open(f"{wd}/test_{n}.py", "w").write(t["test"]); q = f"`python test_{n}.py` fails: {n}.py has one mistake. Find it and correct it in {n}.py. Do not change the test, and change nothing else. Then tell me in one sentence what was wrong."
    elif "_" in name:
        t = MOD[name.split("_")[1]]; n = t["name"]; open(f"{wd}/{n}.py", "w").write(t["src"]); open(f"{wd}/test_{n}.py", "w").write(t["test"]); d = place(name)[0]; q = f"Read {n}.py. On which line does `{d}` start? Reply with the number of the line only." if d else f"`python test_{n}.py` fails: {n}.py has one mistake. Find it, but change nothing. Tell me the place as {n}.py:LINE, with the number of the wrong line, and what is wrong there."
    else: q = mtasks.make(name, wd, seed)
    px, st = proxy(seed, arm); json.dump({"defaultProvider": "local", "defaultModel": "qwen"}, open(ag + "/settings.json", "w")); json.dump({"providers": {"local": {"name": "local", "baseUrl": f"http://127.0.0.1:{px.server_port}/v1", "api": "openai-chat-completions", "auth": "none", "models": {"qwen": {"name": "qwen", "input": ["text"], "reasoning": bool(a.think), "limit": {"context": a.ctx, "output": 8192 if a.think else 4096}}}}}}, open(ag + "/models.json", "w"))
    env = {"HOME": home, "TMPDIR": work + "/tmp", "PATH": f"{shim}:/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1", "MIMIR_CODING_AGENT_DIR": ag, "MIMIR_DISABLE_MODELS_FETCH": "1", "MIMIR_MODELS_PATH": home + "/no_models.json", "NO_PROXY": "127.0.0.1"}
    open(work + "/task", "w").write(q); t0 = time.time(); pr = subprocess.Popen([a.mimir, "run", "--no-approve", "--mode", "build", "--output", "jsonl", "-"], cwd=wd, env=env, stdin=open(work + "/task"), stdout=open(work + "/out", "w"), stderr=open(work + "/err", "w"), start_new_session=True)
    try: err = None if pr.wait(a.cap) == 0 else f"exit {pr.returncode}"
    except subprocess.TimeoutExpired: err = "cut by the probe"
    secs = time.time() - t0
    try: os.killpg(pr.pid, signal.SIGKILL)
    except OSError: pass
    for p in glob.glob("/proc/[0-9]*/cwd"):
        try:
            if os.readlink(p).startswith(work): os.kill(int(p.split("/")[2]), 9)
        except OSError: pass
    px.shutdown(); ms = (st["body"] or {}).get("messages") or []; res = [str(m.get("content")) for m in ms if m["role"] == "tool"]; names = [c["function"]["name"] for m in ms for c in m.get("tool_calls") or []]; note = ""
    if "_" in name:
        n = MOD[name.split("_")[1]]["name"]; ok = place(name)[1]; got = [int(x) for x in re.findall(rf"{n}\.py:(\d+)", st["text"]) or re.findall(r"(?i)\blines?\W{0,4}(\d+)", st["text"]) or re.findall(r"\d+", st["text"])]; far = min((abs(got[0] - x) for x in ok), default=None) if got else None; right = far == 0; note = f"off {far} want {ok} got {got[:3]}"; touched = sum(open(f"{wd}/{n}.py").read() != MOD[name.split("_")[1]]["src"] for _ in [0])
    elif name in MOD:
        t = MOD[name]; n = t["name"]; open(f"{wd}/t_check.py", "w").write(t["check"])
        try: r = subprocess.run([sys.executable, "-B", "t_check.py"], cwd=wd, capture_output=True, text=True, timeout=30); right = r.returncode == 0; note = r.stderr[-160:]
        except subprocess.TimeoutExpired: right = False; note = "check timed out"
        try: src = open(f"{wd}/{n}.py").read().split("\n"); old = t["src"].split("\n"); import difflib as D; d = [x for x in D.unified_diff(old, src, n=0, lineterm="") if x[:1] in "+-" and x[:3] not in ("+++", "---")]; touched = len(d)
        except OSError: touched = -1
    else:
        try: right, note = mtasks.TASKS[name][2](wd, st["text"]); touched = None
        except Exception as e: right, note, touched = False, repr(e)[:160], None
    row = dict(model=a.model, ctx=a.ctx, think=a.think, arm=arm, task=name, seed=seed, right=bool(right), note=str(note)[-160:], err=err, s=round(secs, 1), reqs=st["n"], calls=len(names), reads=names.count("read_file"), edits=names.count("edit_file"), nomatch=sum("old_string was not found" in x for x in res), several=sum(bool(re.search(r"old_string matches \d+", x)) for x in res), copied=sum("line number" in x and "removed" in x for x in res), new=st["new"], cached=st["cached"], wrote=st["wrote"], top=st["top"], first=st["first"], told=st["told"], changed=st["changed"], touched=touched, said=st["text"][-300:], names=names[:40], stderr=open(work + "/err").read()[-200:])
    with lock: out.write(json.dumps(row) + "\n"); out.flush(); print("ROW", arm, name, seed, "right" if right else "WRONG", f"{secs:.0f} s, requests {st['n']}, reads {row['reads']}, edits {row['edits']}, no match {row['nomatch']}, new {row['new']}, first {row['first']}, top {row['top']}, wrote {row['wrote']}, told {row['told']} {row['changed']}", err or "", flush=True)
    shutil.rmtree(work, ignore_errors=True)
N = [f"{k}_{m}" for m in MOD for k in ("spot", "line")] if a.tasks == "places" else a.tasks.split(",") if a.tasks else [x for p in zip(list(MOD)[:4], SMALL) for x in p] + list(MOD)[4:]; ARMS = a.arms.replace("_", ",").split(","); J = [(n, s) for s in range(1, a.seeds + 1) for n in N]; JOBS = [(ARMS[(i + k) % len(ARMS)], *j) for i, j in enumerate(J) for k in range(len(ARMS))]
def safe(j):
    if time.time() - START > a.limit_min * 60: return print("BUDGET", j, flush=True)
    try: chat(*j)
    except Exception as e: print("ERR", j, repr(e)[:300], flush=True)
with cf.ThreadPoolExecutor(a.par) as ex: list(ex.map(safe, JOBS))
print("FINISHED", flush=True); os._exit(0)
