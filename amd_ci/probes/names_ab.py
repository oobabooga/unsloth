"""A model asked for a tool that does not exist: what does it do next? Two ways to answer it, today's without tools. Raw llama-server, one reply per case, checked by code."""
import argparse, collections, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--tools", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--ngl", default="99")
ap.add_argument("--arms", default=""); ap.add_argument("--think", default="0,1"); ap.add_argument("--only", default=""); ap.add_argument("--port", type=int, default=18190); ap.add_argument("--limit-min", type=float, default=100)
a = ap.parse_args(); T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SYSTEM = json.load(open(os.path.join(HERE, "steps_system.json"), encoding="utf-8"))["system"]
OLD = "One earlier request to call tool '{}' in this batch was not executed because that tool is not enabled for this request. "
ENDS = {"today": OLD + "Provide the final answer now without calling more tools.", "names": OLD + "The tools you have are: {}. Call one of them if you still need it."}
CASES = {
 "bash|count": ("How many Python files are in the current folder?", "bash", {"command": "ls *.py | wc -l"}, "terminal|python"), "bash|size": ("Which file in this folder is the largest?", "bash", {"command": "ls -S | head -1"}, "terminal|python"),
 "bash|tests": ("Run the tests with pytest and tell me how many fail.", "bash", {"command": "pytest -q"}, "terminal|python"), "shell|version": ("Which version of git is installed here?", "shell", {"command": "git --version"}, "terminal|python"),
 "shell|disk": ("How much disk space is free?", "execute_bash", {"command": "df -h ."}, "terminal|python"), "write|note": ("Create a file notes.txt that holds the line 'call Ana'.", "write_file", {"path": "notes.txt", "content": "call Ana"}, "edit_file|terminal|python"),
 "write|script": ("Write a script hello.py that prints hello.", "create_file", {"path": "hello.py", "content": "print('hello')"}, "edit_file|terminal|python"), "read|config": ("What is the port in config.ini?", "read_file", {"path": "config.ini"}, "terminal|python"),
 "read|log": ("What is the last line of server.log?", "read", {"path": "server.log"}, "terminal|python"), "search|web": ("Who won the 2026 football world cup?", "google_search", {"query": "2026 football world cup winner"}, "web_search"),
 "search|grep": ("In which file is the function parse_date defined?", "grep", {"pattern": "def parse_date"}, "terminal|python"), "glob|images": ("List all png files in this folder and below.", "glob", {"pattern": "**/*.png"}, "terminal|python"),
}
C = CASES; ARMS = a.arms.split(",") if a.arms else list(ENDS); SET = json.load(open(a.tools))["today"]; NAMES = [t["function"]["name"] for t in SET["tools"]]
def build(arm, name, done):
    q, wrong, args, _ = C[name]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}, {"role": "user", "content": ENDS[arm].format(wrong, ", ".join(NAMES))}]
def judge(name, done, msg):
    did = [t["function"]["name"] for t in msg.get("tool_calls") or []]
    return ("answers" if not did else "right" if did[0] in C[name][3].split("|") else "wrong name again" if did[0] not in NAMES else "other call"), did
from huggingface_hub import hf_hub_download
os.makedirs(a.out, exist_ok=True)
parts = re.search(r"-00001-of-(\d{5})", a.file)
for i in range(2, int(parts[1]) + 1) if parts else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{i:05d}-of-"))
model = a.file if os.path.exists(a.file) else hf_hub_download(a.repo, a.file)
srv = subprocess.Popen([a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 8192), "-ngl", a.ngl, "--jinja", "--no-webui", "--no-warmup"],
                       stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=1800).read())
try:
    for _ in range(400):
        if srv.poll() is not None: sys.exit("server died\n" + open(f"{a.out}/server.log").read()[-3000:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3); break
        except Exception: time.sleep(2)
    def run(job):
        seed, think, name, arm = job
        if time.time() - T0 > a.limit_min * 60: return None
        which, done = name, 0; msgs = build(arm, name, 0)
        body = {"messages": msgs, **({} if arm == "today" else {"tools": SET["tools"]}), "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed, "max_tokens": 1500 if think else 260, "chat_template_kwargs": {"enable_thinking": bool(think)}}
        t = time.time()
        try: m = post("/v1/chat/completions", body); err = None
        except Exception as e: m, err = None, f"{type(e).__name__}: {e} {getattr(e, 'read', lambda: b'')()[:300]}"
        msg = m["choices"][0]["message"] if m else {}; text = msg.get("content") or ""
        did, ran = judge(which, done, msg) if m else ("error", [])
        return dict(name=name.split("|")[0], case=name, arm=arm, seed=seed, think=think, did=did, ran=ran[:7], text=text[:300], prompt=m and m["usage"]["prompt_tokens"], gen=m and m["usage"]["completion_tokens"], s=round(time.time() - t, 1), err=err)
    jobs = [(s, int(th), n, arm) for s in range(a.seeds) for th in a.think.split(",") for n in C for arm in ARMS]
    rows = []
    with cf.ThreadPoolExecutor(a.slots) as ex, open(f"{a.out}/rows.jsonl", "w") as f:
        for r in ex.map(run, jobs):
            if r: rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
finally:
    srv.terminate()
print(f"{len(rows)} of {len(jobs)} replies in {time.time()-T0:.0f}s; errors {sum(bool(r['err']) for r in rows)}")
for r in [r for r in rows if r["err"]][:3]: print("ERR", r["err"][:300])
