"""After a failed edit_file call: does the model get the edit in? Recorded prompts, this checkout's own tools, up to 4 calls each. Raw llama-server."""
import argparse, concurrent.futures as cf, glob, json, os, re, shutil, socket, subprocess, sys, threading, time, urllib.request
ap = argparse.ArgumentParser()
for k in ("repo", "file", "server", "samples", "out", "key", "checkout"): ap.add_argument("--" + k, required=True)
ap.add_argument("--think", default="off"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--slots", type=int, default=5); ap.add_argument("--steps", type=int, default=4)
ap.add_argument("--n-predict", type=int, default=3000); ap.add_argument("--limit-min", type=float, default=100); ap.add_argument("--arms", default="now,none,fix")
a = ap.parse_args(); T0 = time.time(); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(f"[{time.time()-T0:7.0f}s]", *x, flush=True)
sys.path.insert(0, os.path.join(a.checkout, "studio", "backend"))
from core.inference import tools
assert os.path.realpath(tools.__file__).startswith(os.path.realpath(a.checkout)), tools.__file__
from core.inference.tool_loop_controller import is_tool_error
from core.inference.tool_call_parser import TOOL_ERROR_NUDGE
NUDGE = {"now": TOOL_ERROR_NUDGE, "none": "", "fix": "\n\nThe call did not work. Use what it says above to correct it, then go on with the task."}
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
def parses(path, text):
    if not path.endswith(".py"): return None
    try: compile(text, path, "exec"); return True
    except Exception: return False
rows, lock, out_f = [], threading.Lock(), open(f"{a.out}/rows.jsonl", "w")
def one(n, s, seed, arm):
    if time.time() - T0 > a.limit_min * 60: return
    sid = f"r{n}s{seed}{arm}"; d = DIRS[sid] = os.path.join(os.path.realpath(a.out), "w", sid); shutil.rmtree(d, ignore_errors=True); name = os.path.basename(s["path"]); os.makedirs(d)
    p = os.path.join(d, name); open(p, "w").write(s["text"]); args = dict(s["args"], path=name)
    error = run_tool("edit_file", args, sid)
    if not error.startswith("Error") or open(p).read() != s["text"]: log("not a failure any more", s["key"], error[:100]); return
    want = str((s["args"]["edits"][0] or {}).get("new_string") or ""); whole = s["kind"] == "exists" and len(want) * 2 >= len(s["text"])
    ms = [dict(m) for m in s["messages"]]; ms[-1]["content"] = error + NUDGE[arm]; steps = []; got = None; tokens = 0
    for k in range(a.steps):
        r = post("/v1/chat/completions", {"messages": ms, "tools": TOOLS, "max_tokens": a.n_predict, "temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.0, "seed": 100 * seed + n, "chat_template_kwargs": {"enable_thinking": a.think == "on"}, "cache_prompt": True})
        c = r["choices"][0]; m = c["message"]; calls = m.get("tool_calls") or []; tokens += r["usage"]["completion_tokens"]
        if not calls: steps.append(dict(tool=None, finish=c["finish_reason"], text=str(m.get("content"))[:300])); break
        ms.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls, **({"reasoning_content": m["reasoning_content"]} if m.get("reasoning_content") else {})})
        for c_ in calls:
            f = c_["function"]
            try: v = json.loads(f["arguments"], strict=False)
            except Exception: v = {}
            if f["name"] == "edit_file" and str(v.get("path") or "").endswith(name): v["path"] = name
            before = open(p).read() if os.path.exists(p) else None; res = run_tool(f["name"], v, sid); after = open(p).read() if os.path.exists(p) else None
            ms.append({"role": "tool", "tool_call_id": c_["id"], "name": f["name"], "content": res[:6000] + (NUDGE[arm] if is_tool_error(res) else "")})
            steps.append(dict(tool=f["name"], args=f["arguments"][:400], res=res[:300], changed=before != after))
            if before != after and got is None: got = dict(step=k + 1, tool=f["name"], same=after is not None and after.strip() == want.strip(), left=len(after or "") / max(1, len(s["text"])), ok=parses(name, after or ""))
        if got: break
    row = dict(n=n, arm=arm, key=s["key"], kind=s.get("label") or ("whole" if whole else "part" if s["kind"] == "exists" else "miss"), src=s["src"], seed=seed, was_ok=parses(name, s["text"]), got=got, tokens=tokens, error=error[:900], steps=steps)
    with lock: rows.append(row); out_f.write(json.dumps(row, ensure_ascii=False) + "\n"); out_f.flush()
def table():
    for kind in ("miss", "none", "part", "whole"):
        rs = [r for r in rows if r["kind"] == kind]
        if rs: print(f"{a.key} {kind:6} runs {len(rs):3}  in the file {sum(bool(r['got']) for r in rs):3}  by edit_file {sum(bool(r['got']) and r['got']['tool'] == 'edit_file' for r in rs):3}  next call {sum(bool(r['got']) and r['got']['step'] == 1 for r in rs):3}  lost half {sum(bool(r['got']) and r['got']['left'] < .5 for r in rs):3}  broke it {sum(bool(r['got']) and bool(r['was_ok']) and r['got']['ok'] is False for r in rs):3}  as sent {sum(bool(r['got']) and r['got']['same'] for r in rs):3}  tokens {sum(r['tokens'] for r in rs) // len(rs)}", flush=True)
try:
    S = [dict(s, key=s["model"]) for s in json.load(open(a.samples)) if s["model"] == a.key]; log(len(S), "samples")
    with cf.ThreadPoolExecutor(a.slots) as ex:
        fs = [ex.submit(one, n, s, seed, arm) for seed in range(a.seeds) for n, s in enumerate(S) for arm in a.arms.split(",")]
        for i, f in enumerate(cf.as_completed(fs)):
            if f.exception(): log("ERROR", repr(f.exception())[:300])
            if i % 12 == 11: log(i + 1, "of", len(fs)); table()
    table()
finally: srv.terminate()
log("DONE")
