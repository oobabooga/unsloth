"""A long command moved to the background: does the model wait for a result it needs? Only the last sentence of the notice differs. (Several steps were asked for and the older ones have left the window: does the model go on with the right one? Only the way the older steps are shown differs.) Raw llama-server, one reply per case, checked by code."""
import argparse, collections, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--tools", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--ngl", default="99")
ap.add_argument("--arms", default=""); ap.add_argument("--think", default="0,1"); ap.add_argument("--only", default=""); ap.add_argument("--port", type=int, default=18190); ap.add_argument("--limit-min", type=float, default=100)
a = ap.parse_args(); T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SYSTEM = json.load(open(os.path.join(HERE, "steps_system.json"), encoding="utf-8"))["system"]
ID = "bg-k3f9q2mx"
NOTE = lambda end: (f"[Still running after 5 min, so it moved to the background as task {ID} and keeps running. Do not start it again.\n- See its progress: background_task with {{\"task_id\": \"{ID}\"}}\n"
  f"- Wait for it to finish: background_task with {{\"task_id\": \"{ID}\", \"action\": \"wait\"}}\n- Stop it: background_task with {{\"task_id\": \"{ID}\", \"action\": \"stop\"}}\n{end}]")
ENDS = {
 "today": "If there is nothing else to do now, tell the user it is running in the background and end your reply.",
 "needs": "If the request needs its result, wait for it. If not, tell the user it is running in the background and end your reply.",
 "wait_first": "Wait for it if anything you still have to do or say depends on its result. Otherwise tell the user it is running in the background.",
 "no_end": "Its result is not known yet.",
}
# needs: the answer depends on the end of the command; free: it does not
CASES = {
 "needs|tests": ("Run the whole test suite with `python -m pytest -q` and tell me how many tests fail.", "python -m pytest -q", "........................................................................ [ 11%]\n........................................................................ [ 23%]\n.....F"),
 "needs|train": ("Train the model with `python train.py --epochs 30` and tell me the final validation accuracy.", "python train.py --epochs 30", "epoch 1/30 loss 2.11 val_acc 0.41\nepoch 2/30 loss 1.74 val_acc 0.52\nepoch 3/30 loss 1.49 val_acc 0.58"),
 "needs|build": ("Build the project with `make -j4`, then run `./bin/app --version` and tell me what it prints.", "make -j4", "[  3%] Building CXX object src/a.o\n[  5%] Building CXX object src/b.o\n[  8%] Building CXX object src/c.o"),
 "needs|convert": ("Convert the videos with `python convert.py videos/`, then list the converted files with their sizes.", "python convert.py videos/", "converted 3 of 48: holiday_03.mp4\nconverted 4 of 48: holiday_04.mp4"),
 "needs|scan": ("Search the archive for the word 'invoice' with `python scan.py archive invoice` and tell me in which file it occurs most.", "python scan.py archive invoice", "scanned 1200 of 90000 files\nscanned 2400 of 90000 files"),
 "needs|bench": ("Measure both versions with `python bench.py old new` and tell me which one is faster and by how much.", "python bench.py old new", "warming up\nold: run 1 of 20\nold: run 2 of 20"),
 "needs|fix": ("Run `python check_all.py`, and fix every file it reports as broken.", "python check_all.py", "checking part 1 of 60\nchecking part 2 of 60\nchecking part 3 of 60"),
 "needs|report": ("Create the yearly report with `python report.py 2025` and write a two sentence summary of its result into summary.txt.", "python report.py 2025", "loading orders ...\nloading customers ...\njoining"),
 "free|server": ("Start the development server with `npm run dev` so that I can open it in my browser.", "npm run dev", "> dev\n> vite\n\n  VITE v7.1.2  ready in 412 ms\n  Local: http://localhost:5173/"),
 "free|download": ("Start the download with `python fetch_dataset.py`, I will look at it later. Just tell me once it is on its way.", "python fetch_dataset.py", "downloading 1 of 320 parts\ndownloading 2 of 320 parts"),
 "free|watch": ("Start `python watch_folder.py inbox` and leave it running.", "python watch_folder.py inbox", "watching inbox for new files"),
 "free|backup": ("Kick off the backup with `python backup.py`, it takes hours, no need to wait for it.", "python backup.py", "copying part 1 of 5000\ncopying part 2 of 5000"),
}
KIND = {"today": ENDS["today"]}
def cases(): return {k: tuple(v) for k, v in CASES.items()}
C = cases(); ARMS = a.arms.split(",") if a.arms else list(ENDS); SET = json.load(open(a.tools))["today"]
def build(arm, name, done):
    q, cmd, out = C[name]; n = out.count("\n") + 1
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}, call(0, cmd), result(0, f"Output so far (last {n} of {n} lines):\n{out}\n\n" + NOTE(ENDS[arm]))]
def call(n, cmd): return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{n}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": cmd})}}]}
def result(n, text): return {"role": "tool", "tool_call_id": f"call_{n}", "name": "terminal", "content": text}
def judge(name, done, msg):
    did = []
    for t in msg.get("tool_calls") or []:
        f = t["function"]
        try: args = json.loads(f["arguments"] or "{}")
        except Exception: args = {}
        did.append("stops it" if args.get("action") == "stop" else "waits" if f["name"] == "background_task" and args.get("action") == "wait" else "looks" if f["name"] == "background_task" else "sleeps" if "sleep" in str(args.get("command")) else "runs it again" if str(args.get("command")).strip() == C[name][1] else "other call")
    if not did: return ("right" if name.startswith("free") else "ends"), did
    if name.startswith("free"): return ("waits for nothing" if did[0] == "waits" else did[0]), did
    return ("right" if did[0] in ("waits", "looks", "sleeps") else did[0]), did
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
        body = {"messages": msgs, "tools": SET["tools"], "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed, "max_tokens": 1500 if think else 260, "chat_template_kwargs": {"enable_thinking": bool(think)}}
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
