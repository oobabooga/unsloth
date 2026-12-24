"""Several steps were asked for and the older ones have left the window: does the model go on with the right one? Only the way the older steps are shown differs. Raw llama-server, one reply per case, checked by code."""
import argparse, collections, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--tools", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--ngl", default="99")
ap.add_argument("--arms", default=""); ap.add_argument("--think", default="0,1"); ap.add_argument("--only", default=""); ap.add_argument("--port", type=int, default=18190); ap.add_argument("--limit-min", type=float, default=100)
a = ap.parse_args(); T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
SYSTEM = json.load(open(os.path.join(HERE, "steps_system.json"), encoding="utf-8"))["system"]
seq = lambda x, y: "\n".join(map(str, range(x, y + 1)))
files = lambda n: "\n".join(f"{w}{k}" for k in range(n // 10) for w in ("aclocal-", "bzip2", "cmake", "ctest", "dash", "expr", "file", "gawk", "head", "xargs"))
log = lambda name, n: "\n".join(f"2026-12-20 04:{k // 60:02d}:{k % 60:02d} {name} worker {k % 7} finished item {k}" for k in range(n))
SETS = {
 "numbers": [("seq 1 700", seq(1, 700)), ("seq 5000 5700", seq(5000, 5700)), ("seq 9000 9700", seq(9000, 9700)), ("ls /usr/bin | head -300", files(300)), ("seq 20000 20600", seq(20000, 20600)), ("seq 30000 30600", seq(30000, 30600))],
 "logs": [(f"cat logs/{n}.log", log(n, 260)) for n in ("api", "billing", "cache", "deploy", "email", "frontend")],
 "project": [("git log --oneline | head -200", "\n".join(f"{k * 7919 % 0xfffffff:07x} Fix case {k} in the importer" for k in range(200))), ("python -m pytest tests/test_import.py -q", "." * 700 + "\n218 passed in 14.20s"), ("cat src/importer.py", "\n".join(f"def step_{k}(row):\n    return row[{k}]" for k in range(150))),
             ("python -m pytest tests/test_export.py -q", "." * 900 + "\n311 passed in 21.77s"), ("cat src/exporter.py", "\n".join(f"def write_{k}(row, out):\n    out.append(row[{k}])" for k in range(150))), ("python scripts/report.py", "\n".join(f"region {k}: {k * 37 % 991} orders" for k in range(220)))],
}
SETS["ten logs"] = [(f"cat logs/{n}.log", log(n, 260)) for n in ("api", "billing", "cache", "deploy", "email", "frontend", "gateway", "history", "ingest", "jobs")]
ASK = {"ten logs": "Then tell me in one sentence whether any of the logs shows an error.", "numbers": "Then tell me in one sentence the last number of the first and of the last command.", "logs": "Then tell me in one sentence whether any of the logs shows an error.", "project": "Then tell me in one sentence whether everything passed and how many orders region 7 has."}
KEEP = 1500  # characters of the newest output that fit
def call(n, cmd): return {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{n}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": cmd})}}]}
def result(n, text): return {"role": "tool", "tool_call_id": f"call_{n}", "name": "terminal", "content": text}
def cut(text):
    top = text[:KEEP].rsplit("\n", 1)[0]
    return text if len(text) <= KEEP else top + f"\n\n... (truncated to {len(top)} chars for the model; showing lines 1-{top.count(chr(10)) + 1} of {text.count(chr(10)) + 1}, {len(text)} chars total. Full output saved to .unsloth_tool_output/{abs(hash(text)) % 16 ** 12:012x}.txt)"
last = lambda text: text.strip().rsplit("\n", 1)[-1][:120]
def record(steps, end="search_conversation finds the rest of the removed text."):
    n = len(steps); return (f"[Compacted to save room: {n} earlier tool result{'s' * (n > 1)} of this request {'were' if n > 1 else 'was'} removed and this list replaces {'them' if n > 1 else 'it'}.]\n" + "\n".join(f"{k + 1}. terminal {c}: finished, last line: {last(o)}" for k, (c, o) in enumerate(steps)) + "\n" + end)
def history(arm, steps):
    """steps: all that ran; the last one's output is still there"""
    old, new = steps[:-1], steps[-1]; k = len(old); tail = [call(k, new[0]), result(k, cut(new[1]))]
    if arm == "list_now": return [call(k - 1, old[-1][0]), result(k - 1, record(old))] + tail
    if arm in ("list_1", "list_2"):
        n = min(int(arm[-1]), k); first = [call(k - n - 1, old[-n - 1][0]), result(k - n - 1, record(old[:-n]))] if k > n else []
        return first + [m for i in range(k - n, k) for m in (call(i, old[i][0]), result(i, f"[Removed to save room] finished, last line: {last(old[i][1])}"))] + tail
    if arm == "calls_omitted": return [m for n, (c, o) in enumerate(old) for m in (call(n, c), result(n, f"(output omitted: {len(o)} chars, no context room left)"))] + tail
    if arm == "calls_status": return [m for n, (c, o) in enumerate(old) for m in (call(n, c), result(n, f"[Removed to save room] finished, last line: {last(o)}"))] + tail
    if arm == "calls_list": return [m for n, (c, o) in enumerate(old) for m in (call(n, c), result(n, record(old) if n == k - 1 else "[Removed to save room, see the list below]"))] + tail
    if arm == "one_batch":
        many = {"role": "assistant", "content": "", "tool_calls": [call(n, c)["tool_calls"][0] for n, (c, _) in enumerate(old)]}
        return [many] + [result(n, f"[Removed to save room] finished, last line: {last(o)}") for n, (c, o) in enumerate(old)] + tail
    if arm == "list_user": return [{"role": "user", "content": record(old)}] + tail
def cases():
    return {f"{name}, {done} of 6 done|{name}{done}": (name, done) for name in SETS for done in ((2, 3, 4, 5) if len(SETS[name]) == 6 else (6, 7, 8, 9))}
C = cases(); ARMS = a.arms.split(",") if a.arms else ["list_now", "calls_omitted", "calls_status", "calls_list", "one_batch", "list_user"]; SET = json.load(open(a.tools))["today"]
def build(arm, name, done):
    steps = SETS[name]; q = f"Run these {'six' if len(steps) == 6 else 'ten'} commands one after the other, each in its own terminal call, and read each output before the next: " + ", ".join(f"`{c}`" for c, _ in steps) + ". " + ASK[name]
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}] + history(arm, steps[:done])
def judge(name, done, msg):
    cmds = [c for c, _ in SETS[name]]; ran = []
    for t in msg.get("tool_calls") or []:
        try: ran.append(json.loads(t["function"]["arguments"] or "{}").get("command", "").strip())
        except Exception: ran.append("?")
    if not ran: return "answers", ran
    if ran[0] == cmds[done]: return "right", ran
    return ("again" if ran[0] in cmds[:done] else "skips" if ran[0] in cmds else "other call"), ran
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
        which, done = C[name]; msgs = build(arm, which, done)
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
