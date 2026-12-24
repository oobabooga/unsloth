"""A call has just left a .py file: does the model get it to parse again? The call runs with this checkout's own tools, then the model plays on. Raw llama-server."""
import argparse, ast, concurrent.futures as cf, glob, json, os, re, shutil, socket, subprocess, sys, threading, time, urllib.error, urllib.request
ap = argparse.ArgumentParser()
for k in ("repo", "file", "server", "samples", "out", "key", "checkout"): ap.add_argument("--" + k, required=True)
ap.add_argument("--think", default="off"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--slots", type=int, default=5); ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--n-predict", type=int, default=6000); ap.add_argument("--seed0", type=int, default=0); ap.add_argument("--groups", default=""); ap.add_argument("--limit-min", type=float, default=80)
a = ap.parse_args(); T0 = time.time(); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(f"[{time.time()-T0:7.0f}s]", *x, flush=True)
sys.path.insert(0, os.path.join(a.checkout, "studio", "backend"))
from core.inference import tools
assert os.path.realpath(tools.__file__).startswith(os.path.realpath(a.checkout)), tools.__file__
DIRS = {}; tools._get_workdir = lambda session_id=None: DIRS[session_id]
NAMES = ("edit_file", "python", "terminal", "web_search", "search_conversation")
TOOLS = [t for t in tools.ALL_TOOLS if t["function"]["name"] in NAMES]; log("tools", [t["function"]["name"] for t in TOOLS], tools.__file__)
from huggingface_hub import hf_hub_download
model = hf_hub_download(a.repo, a.file)
shards = re.search(r"-00001-of-(\d+)\.gguf$", a.file)
for k in range(2, int(shards[1]) + 1) if shards else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{k:05d}-of-"))
with socket.socket() as s_: s_.bind(("127.0.0.1", 0)); port = s_.getsockname()[1]
srv = subprocess.Popen([a.server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 24576), "-ngl", "99", "--jinja", "--no-webui", "-fa", "on"], stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT)
def post(path, body, timeout=1800):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())
for _ in range(400):
    if srv.poll() is not None: print(open(f"{a.out}/server.log").read()[-3000:]); sys.exit("server died")
    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
    except Exception: time.sleep(2)
log("server up")
def run_tool(name, args, sid):
    if name == "web_search": return "No results found."
    if name == "search_conversation": return "No earlier turns of this conversation are archived."
    try: return re.sub(r"\n__FILES__:.*", "", str(tools.execute_tool(name, args, session_id=sid, timeout=60)), flags=re.S)
    except Exception as e: return f"Error: {e!r}"[:400]
NOTE = "has a syntax error now"
def parses(text):
    try: ast.parse(text); return True
    except Exception: return False
rows, lock, out_f = [], threading.Lock(), open(f"{a.out}/rows.jsonl", "w")
def one(n, s, seed):
    if time.time() - T0 > a.limit_min * 60: return
    sid = f"r{n}s{seed}"; d = DIRS[sid] = os.path.join(os.path.realpath(a.out), "w", sid); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); p = os.path.join(d, s["file"])
    for k, v in s["before"].items(): os.makedirs(os.path.dirname(os.path.join(d, k)), exist_ok=True); open(os.path.join(d, k), "w", encoding="utf-8").write(v)
    look = lambda: open(p, encoding="utf-8", errors="replace").read() if os.path.isfile(p) else None
    first = run_tool(s["name"], dict(s["args"]), sid); start = look()
    if start != s["after"]: log("VOID: the call left another file here", s["id"], repr(first[:160])); return
    ms = [dict(m) for m in s["messages"]]; ms.append(dict(s["result"], content=first)); steps = []; errs = []; tokens = 0; now = start
    for k in range(a.steps):
        r = None
        for again in range(3):
            try: r = post("/v1/chat/completions", {"messages": ms, "tools": TOOLS, "max_tokens": a.n_predict, "temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.0, "seed": 1000 * seed + n + 77777 * again, "chat_template_kwargs": {"enable_thinking": a.think == "on"}, "cache_prompt": True}); break
            except urllib.error.HTTPError as e: err = f"{e.code} {e.read()[:300]!r}"; errs.append((k, err)); log("RETRY", s["id"], seed, k, err)
        if r is None: k -= 1; break
        c = r["choices"][0]; m = c["message"]; calls = m.get("tool_calls") or []; tokens += r["usage"]["completion_tokens"]
        if not calls: steps.append(dict(tool=None, finish=c["finish_reason"], text=str(m.get("content"))[:1500], ok=now is not None and parses(now))); break
        ms.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls, **({"reasoning_content": m["reasoning_content"]} if m.get("reasoning_content") else {})})
        for c_ in calls:
            f = c_["function"]
            try: v = json.loads(f["arguments"], strict=False)
            except Exception: v = {}
            if f["name"] == "edit_file" and str(v.get("path") or "").startswith("/") and str(v["path"]).endswith("/" + s["file"]): v["path"] = s["file"]
            sent = f["arguments"]; res = run_tool(f["name"], v, sid) if v or not sent.strip().strip('{}') else "Error: the arguments of this call were cut off, so it did not run."; after = look()
            if not v: f["arguments"] = "{}"
            ms.append({"role": "tool", "tool_call_id": c_["id"], "name": f["name"], "content": res if len(res) <= 6000 else res[:4000] + "\n...\n" + res[-2000:]})
            steps.append(dict(req=k, tool=f["name"], text=str(m.get("content") or "")[:400], args=sent[:2500], finish=c["finish_reason"], res=res[:700] + ("\n...\n" + res[-500:] if len(res) > 1200 else res[700:]), note=NOTE in res, trace=bool(re.search("SyntaxError|IndentationError|TabError", res)), changed=after != now, ok=after is not None and parses(after), size=len(after or ""))); now = after
    row = dict(n=n, id=s["id"], group=s["group"], how=s.get("how"), own=s.get("own"), key=a.key, seed=seed, told=NOTE in first, start_ok=parses(start), start_len=len(start), end_ok=now is not None and parses(now), end=now, tokens=tokens, requests=k + 1, errs=errs, first=first[-900:], steps=steps)
    with lock: rows.append(row); out_f.write(json.dumps(row, ensure_ascii=False) + "\n"); out_f.flush()
    shutil.rmtree(d, ignore_errors=True)
def table():
    for g in dict.fromkeys(r["group"] for r in rows):
        rs = [r for r in rows if r["group"] == g]; print(f"{a.key} {g:9} runs {len(rs):3}  told {sum(r['told'] for r in rs):3}  parses after the next call {sum(r['steps'][0]['ok'] for r in rs if r['steps']):3}  at the end {sum(r['end_ok'] for r in rs):3}  tokens {sum(r['tokens'] for r in rs) // len(rs)}", flush=True)
try:
    S = [s for s in json.load(open(a.samples)) if not a.groups or s["group"] in a.groups.split("+")]; log(len(S), "samples")
    with cf.ThreadPoolExecutor(a.slots) as ex:
        fs = [ex.submit(one, n, s, seed) for seed in range(a.seed0, a.seed0 + a.seeds) for n, s in enumerate(S)]
        for i, f in enumerate(cf.as_completed(fs)):
            if f.exception(): log("ERROR", repr(f.exception())[:300])
            if i % 12 == 11: log(i + 1, "of", len(fs)); table()
    table()
finally: srv.terminate()
log("DONE")
