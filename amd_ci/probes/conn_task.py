"""Bug fixing tasks through Studio's tool loop over a Custom connection to a llama-server. A recorder between the two keeps every request."""
import argparse, json, os, sys, tempfile, threading, time, socket, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ap = argparse.ArgumentParser()
for k, d in dict(repo="", file="", out=None, arm="main", tasks="fix_words,fix_grids,fix_ledger", seeds="1", upstream="").items(): ap.add_argument("--" + k, default=d)
ap.add_argument("--ctx", type=int, default=16384); ap.add_argument("--limit", type=float, default=600); a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_write, fix_tasks
long_write.TASKS.update(fix_tasks.TASKS)
if not a.upstream:
    from compact_model_eval import pin_llama_cpp
    print("LLAMA_CPP", pin_llama_cpp(), flush=True)
os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="connhome_")
sys.path.insert(0, os.environ["STUDIO_BACKEND"])
import uvicorn
import main as studio_main
from auth import authentication as auth
from routes import inference as R
from core.inference import external_tool_transport as T
from core.inference.tools import _get_workdir
from storage import studio_db
print("TREE", T.__file__, flush=True)
app = studio_main.app
for f in (auth.get_current_subject, auth.get_current_subject_allow_password_change): app.dependency_overrides[f] = lambda: "unsloth"
UP, KEY = a.upstream, {}
if not UP:
    from huggingface_hub import hf_hub_download
    from core.inference.llama_cpp import GgufLoadIntent
    b = R.get_llama_cpp_backend()
    ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=hf_hub_download(a.repo, a.file), n_ctx=a.ctx, disable_vision=True, n_parallel=1))
    UP, KEY = b.base_url, b._auth_headers or {}
    KEY = KEY() if callable(KEY) else KEY
    print("LOADED", ok, a.repo, "asked", a.ctx, "effective", b._effective_context_length, "reasoning", b.supports_reasoning, "gpu_offload", getattr(b, "_gpu_offload_active", None), flush=True)
REC, SEED = [], [1]
class Recorder(BaseHTTPRequestHandler):
    """Forwards to the llama-server; adds the run's seed, which a connection does not send."""
    def log_message(self, *x): pass
    def forward(self, data=None):
        row = None
        if data is not None and self.path.endswith("/chat/completions"):
            body = json.loads(data); body["seed"] = SEED[0]; data = json.dumps(body).encode()
            row = dict(at=time.time(), messages=body.get("messages") or [], keys=sorted(body), usage=None, finish=None, think=0, status=None, max_tokens=body.get('max_tokens'), text='', thought='', args=''); REC.append(row)
        req = urllib.request.Request(UP + self.path, data, {"Content-Type": "application/json", **KEY})
        try: r = urllib.request.urlopen(req, timeout=a.limit + 60)
        except urllib.error.HTTPError as e: r = e
        if row is not None: row["status"] = r.status
        self.send_response(r.status); self.send_header("Content-Type", r.headers.get("Content-Type", "application/json")); self.send_header("Connection", "close"); self.end_headers()
        try:
            for line in r:
                self.wfile.write(line); self.wfile.flush()
                if row is None: continue
                if row["status"] >= 400: row["error"] = line.decode("utf-8", "replace")[:400]
                if line.startswith(b"data: {"):
                    e = json.loads(line[6:]); t = e.get("timings") or {}
                    if e.get("usage"): row["usage"] = {q: e["usage"].get(q) for q in ("prompt_tokens", "completion_tokens")}
                    if t: row["predicted"] = t.get("predicted_n")
                    for c in e.get("choices") or []: row["think"] += len((c.get("delta") or {}).get("reasoning_content") or ""); row["finish"] = c.get("finish_reason") or row["finish"]; d = c.get("delta") or {}; row["thought"] += d.get("reasoning_content") or ""; row["text"] += d.get("content") or ""; row["args"] += "".join((t.get("function") or {}).get("arguments") or "" for t in d.get("tool_calls") or [])
        except (BrokenPipeError, ConnectionResetError): row and row.update(cut=True)
        finally: r.close()
    def do_GET(self): self.forward()
    def do_POST(self): self.forward(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
rec = ThreadingHTTPServer(("127.0.0.1", 0), Recorder); threading.Thread(target=rec.serve_forever, daemon=True).start()
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")); threading.Thread(target=server.run, daemon=True).start()
while not server.started: time.sleep(0.5)
out = {"arm": a.arm, "runs": []}
for seed in map(int, a.seeds.split(",")):
    for task in a.tasks.split(","):
        spec = long_write.TASKS[task]; SEED[0] = seed; REC.clear(); tid = f"conn-{a.arm}-{task}-{seed}"; t0 = time.time(); answer = [""]; errors = []; stop = "done"
        studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
        work = _get_workdir(tid)
        for name, text in spec.get("setup", {}).items(): open(os.path.join(work, name), "w").write(text)
        body = dict(provider_type="custom", provider_base_url=f"http://127.0.0.1:{rec.server_address[1]}/v1", model=a.repo or "m", stream=True, stream_options={"include_usage": True}, messages=[{"role": "user", "content": spec["prompt"]}],
                    temperature=0.6, top_p=0.95, top_k=20, enable_thinking=True, thread_id=tid, session_id=tid, permission_mode="off", sandbox_level="low", enable_tools=True, enabled_tools=["python", "terminal", "edit_file"],
                    max_tool_calls_per_message=60, tool_call_timeout=120)
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x"})
        try:
            with urllib.request.urlopen(req, timeout=a.limit + 60) as r:
                for line in r:
                    if line.startswith(b"data: {"):
                        e = json.loads(line[6:])
                        if e.get("error"): errors.append(str(e["error"])[:400])
                        for c in e.get("choices") or []: answer[0] += (c.get("delta") or {}).get("content") or ""
                    if time.time() - t0 > a.limit: stop = "time limit"; break
        except urllib.error.HTTPError as e: errors.append(e.read().decode("utf-8", "replace")[:400])
        except Exception as e: errors.append(repr(e)[:400])
        secs = round(time.time() - t0, 1); time.sleep(3); rows = list(REC)
        own = [[m for m in r["messages"] if m.get("role") == "assistant" and m.get("tool_calls")] for r in rows]
        carry = [sum(bool(m.get("reasoning_content") or m.get("reasoning")) for m in o) for o in own]
        score = long_write.score(task, work)
        run = dict(arm=a.arm, task=task, seed=seed, score=score, secs=secs, stopped=stop, errors=errors[:3], requests=len(rows), calls=max([len(o) for o in own] or [0]), output=sum((r["usage"] or {}).get("completion_tokens") or r.get("predicted") or 0 for r in rows),
                   peak_prompt=max([(r["usage"] or {}).get("prompt_tokens") or 0 for r in rows] or [0]), followups=sum(bool(o) for o in own), carrying=sum(bool(c) for c in carry), thoughts_streamed=sum(r["think"] > 0 for r in rows), refused=sum((r["status"] or 0) >= 400 for r in rows),
                   replies=[dict({k: r.get(k) for k in ("status", "finish", "usage", "think", "error", "cut")}, thoughts_sent=c) for r, c in zip(rows, carry)], keys=rows[0]["keys"] if rows else [], second=[{k: (str(v)[:200]) for k, v in m.items()} for m in (rows[1]["messages"] if len(rows) > 1 else [])], answer=answer[0][-1500:])
        run["story"] = dict(messages=rows[-1]["messages"] if rows else [], last={k: rows[-1][k][:4000] + " ... " + rows[-1][k][-3000:] for k in ("text", "thought", "args")} if rows else {}, max_tokens=[r["max_tokens"] for r in rows])
        out["runs"].append(run); print("RUN", a.arm, task, seed, "right", score.get("right"), "calls", run["calls"], "out", run["output"], "secs", secs, "peak", run["peak_prompt"], "followups", run["followups"], "carrying", run["carrying"], stop, errors[:1], flush=True)
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
if not a.upstream: b.unload_model()
os._exit(0)
