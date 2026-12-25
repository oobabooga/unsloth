"""One open-ended request against the real Studio server, sent and continued as the app does. Logs every event the user or model sees."""
import argparse, asyncio, json, os, re, sys, tempfile, threading, time, urllib.request
ap = argparse.ArgumentParser()
for k, d in dict(repo=None, file=None, ctx="4096", effort="xhigh", out=None, arm="base", files="", prompt="Create a Flappy Bird game in HTML and fix bugs", follow="", task="", think="on").items(): ap.add_argument("--" + k, default=d)
ap.add_argument("--limit", type=float, default=1200); ap.add_argument("--app_limit", type=int, default=3); ap.add_argument("--seed", type=int, default=1); a = ap.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compact_model_eval import pin_llama_cpp
import long_write, fix_tasks, lang_tasks
long_write.TASKS.update(fix_tasks.TASKS); long_write.TASKS.update(lang_tasks.TASKS)
START = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "starts.json")))[a.task] if "@" in a.task else None; NAME_ = a.task; a.task = a.task.split("@")[0]
if a.task: a.prompt = long_write.TASKS[a.task]["prompt"]
print("LLAMA_CPP", pin_llama_cpp(), flush=True)
os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="realhome_")
sys.path.insert(0, os.environ["STUDIO_BACKEND"])
import uvicorn
from huggingface_hub import hf_hub_download
import main as studio_main
from auth import authentication as auth
from routes import inference as R
from core.inference.llama_cpp import GgufLoadIntent
import core.inference.llama_cpp as L
from storage import studio_db
print("TREE", L.__file__, flush=True)
app = studio_main.app
for f in (auth.get_current_subject, auth.get_current_subject_allow_password_change): app.dependency_overrides[f] = lambda: "unsloth"
def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on. min_p is left to the server."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "presence_penalty") if c.get(k) is not None}
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(a.repo, a.think == "on")
import re as _re
shards = _re.search(r"-00001-of-(\d+)\.gguf$", a.file)
for k in range(2, int(shards[1]) + 1) if shards else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{k:05d}-of-"))
path = hf_hub_download(a.repo, a.file); b = R.get_llama_cpp_backend(); PROMPTS = []; real = b._stream_with_retry
# The recorded answer comes first, in the parts a 4K window cuts it into; from there on the model itself goes on.
import http.server
PARTS = []
if START:
    t = START["text"]; PARTS = [t[:9000]] + [t[k:k + 3300] for k in range(9000, len(t), 3300)]
    if len(PARTS) > 1 and len(PARTS[-1]) < 900: PARTS[-2:] = [PARTS[-2] + PARTS[-1]]
SERVED = [0]
class Recorded(http.server.BaseHTTPRequestHandler):
    def log_message(self, *x): pass
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0)); part = PARTS[SERVED[0]]; SERVED[0] += 1
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        for k in range(0, len(part), 60): self.wfile.write(("data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": part[k:k + 60]}, "finish_reason": None}]}) + "\n\n").encode())
        n = max(1, len(part) // 3)
        self.wfile.write(("data: " + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}) + "\n\n" + "data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": n, "total_tokens": 1000 + n}}) + "\n\ndata: [DONE]\n\n").encode())
FAKE = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Recorded)
import threading as _th; _th.Thread(target=FAKE.serve_forever, daemon=True).start()
def spy(client, url, payload, *x, **k):
    PROMPTS.append(json.loads(json.dumps(payload.get("messages"))))
    if SERVED[0] < len(PARTS) and url.endswith("/chat/completions"): url = f"http://127.0.0.1:{FAKE.server_address[1]}/v1/chat/completions"
    return real(client, url, payload, *x, **k)
TRACE = []; real_iter = b._iter_text_cancellable
def iter_spy(*x, **k):
    """One row per model reply: what it consisted of, where it stopped, what the prompt was."""
    row = dict(n=len(TRACE), think="", text="", calls={}, finish=None, usage=None, messages=PROMPTS[-1] if PROMPTS else None); TRACE.append(row); buf = ""
    def feed(line):
        if not line.startswith("data: {"): return
        try: e = json.loads(line[6:])
        except ValueError: return
        if e.get("usage"): row["usage"] = {q: e["usage"].get(q) for q in ("prompt_tokens", "completion_tokens")}
        for c in e.get("choices") or []:
            d = c.get("delta") or {}; row["think"] += d.get("reasoning_content") or ""; row["text"] += d.get("content") or ""; row["finish"] = c.get("finish_reason") or row["finish"]
            for t in d.get("tool_calls") or []:
                f = t.get("function") or {}; q = row["calls"].setdefault(t.get("index", 0), ["", ""]); q[0] += f.get("name") or ""; q[1] += f.get("arguments") or ""
    for chunk in real_iter(*x, **k):
        try:
            buf += chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace"); *lines, buf = buf.split("\n")
            for line in lines: feed(line.strip())
        except Exception as e: row["spy_error"] = repr(e)
        yield chunk
    feed(buf.strip())
b._iter_text_cancellable = iter_spy
import socket
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")); threading.Thread(target=server.run, daemon=True).start()
while not server.started: time.sleep(0.5)
def post(body, on):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x"})
    try:
        with urllib.request.urlopen(req, timeout=a.limit + 60) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if line.startswith("data: ") and line != "data: [DONE]": on(json.loads(line[6:]))
                if a.task and time.time() - t0 > a.limit: return
    except urllib.error.HTTPError as e: on({"http_error": e.code, "text": e.read().decode("utf-8", "replace")[:1500]})
out = {"arm": a.arm, "repo": a.repo, "runs": []}
for ctx in map(int, a.ctx.split(",")):
    ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1)); b._stream_with_retry = spy
    print("LOADED", ok, a.repo, "asked", ctx, "effective", b._effective_context_length, "tools", b.supports_tools, "reasoning", b.supports_reasoning, getattr(b, "reasoning_style", None), "gpu_offload", getattr(b, "_gpu_offload_active", None), flush=True)
    tid = f"real-{ctx}-{a.arm}-{a.task}-{a.seed}"; t0 = time.time(); PROMPTS.clear(); TRACE.clear(); legs = []; stop_why = ""
    msgs = [{"role": "user", "content": a.prompt}]
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
    studio_db.upsert_chat_message({"id": tid + "-0", "threadId": tid, "role": "user", "content": [{"type": "text", "text": a.prompt}], "createdAt": 2})
    from core.inference.tools import _get_workdir as _wd
    for name, text in (long_write.TASKS.get(a.task) or {}).get("setup", {}).items(): open(os.path.join(_wd(tid), name), "w").write(text)
    body = dict(model=a.repo, stream=True, stream_options={"include_usage": True}, context_overflow="truncate_oldest", **SAMPLE, seed=a.seed, thread_id=tid, session_id=tid,
                enable_thinking=a.think == "on", **({"reasoning_effort": a.effort} if a.think == "on" else {}), permission_mode="off", sandbox_level="low", enable_tools=True, enabled_tools=["web_search", "python", "terminal", "edit_file"], auto_heal_tool_calls=True, nudge_tool_calls=True,
                deduplicate_tool_calls=True, max_tool_calls_per_message=200, tool_call_timeout=300)
    thought = answer = ""; n = 0
    while True:
        leg = {"start": round(time.time() - t0, 1), "events": [], "finish": None}; legs.append(leg); th = [""]; an = [""]; last = [None]; tr = {}  # as shouldAutoContinue reads it
        def on(e):
            for c in e.get("choices") or []:
                d = c.get("delta") or {}
                for key, box, tag in (("reasoning_content", th, "think"), ("content", an, "text")):
                    if d.get(key):
                        box[0] += d[key]
                        if last[0] == tag: leg["events"][-1][2] += len(d[key])
                        else: leg["events"].append([round(time.time() - t0, 1), tag, len(d[key])])
                        last[0] = tag
                if c.get("finish_reason"): leg["finish"] = c["finish_reason"]
            rest = {k: v for k, v in e.items() if k not in ("id", "object", "created", "model", "choices", "system_fingerprint")}
            if rest and set(rest) != {"usage"}: last[0] = None; leg["events"].append([round(time.time() - t0, 1), "event", json.dumps(rest, ensure_ascii=False)[:1200]])
            if isinstance(e.get("context_truncated"), dict): tr.update(e["context_truncated"])
            if e.get("usage"): leg["usage"] = e["usage"]
            if "reasoning_checkpoint" in e: leg["reasoning_checkpoint"] = e["reasoning_checkpoint"]
            if "http_error" in e or e.get("error"): leg["error"] = e
        send = dict(body, messages=msgs + ([{"role": "assistant", "content": answer, **({"reasoning_content": thought} if thought else {})}] if n else []), **({"continue_final_message": True} if n else {}))
        post(send, on); thought += th[0]; answer += an[0]; leg.update(think=len(th[0]), text=len(an[0]))
        print("LEG", n, "ctx", ctx, "finish", leg["finish"], "checkpoint", leg.get("reasoning_checkpoint"), "think", len(th[0]), "text", len(an[0]), "secs", round(time.time() - t0), str(leg.get("error", ""))[:300], flush=True)
        if time.time() - t0 > a.limit: stop_why = "time limit of this test"; break
        if leg["finish"] != "length" or leg.get("reasoning_checkpoint") is False: stop_why = f"finish {leg['finish']}, checkpoint {leg.get('reasoning_checkpoint')}"; break
        n += 1
        leg["prompt_target"] = tr.get("prompt_target"); leg["fits"] = tr.get("fits")
        if leg.get("reasoning_checkpoint") is None and tr.get("fits") is False: stop_why = "the app does not continue: the chat does not fit"; break
        if leg.get("reasoning_checkpoint") is None and (tr.get("prompt_target") or 0) > 0 and -(-(len(thought) + len(answer)) // 4) >= tr["prompt_target"]: stop_why = "the app does not continue a reply this long"; break
        if n > a.app_limit: stop_why = "the app stops continuing here"; break
    calls = [e[2] for leg in legs for e in leg["events"] if e[1] == "event" and "tool" in e[2][:80]]
    made = {}
    try:
        from core.inference.tools import _get_workdir
        w = _get_workdir(tid)
        for d, _, fs in os.walk(w):
            for f in fs:
                p = os.path.join(d, f); rel = os.path.relpath(p, w)
                if not rel.startswith(".") and os.path.getsize(p) < 400_000: made[rel] = open(p, errors="replace").read()
    except Exception as e: made["error"] = repr(e)
    scored = {}
    if a.task:
        try: scored = (lang_tasks if a.task in lang_tasks.TASKS else long_write).score(a.task, _get_workdir(tid))
        except Exception as e: scored = dict(right=0, there=0, of=14, error=repr(e)[:200], wrong=[])
        print("SCORE", a.arm, a.task, a.seed, ctx, json.dumps(scored), flush=True)
    steer = sorted({m["content"][:600] for ms in PROMPTS for m in ms or [] if isinstance(m.get("content"), str) and m["role"] in ("user", "system") and m["content"] != a.prompt}, key=len)
    out["runs"].append(dict(arm=a.arm, start=NAME_, served=SERVED[0], parts=len(PARTS), task=a.task, score=scored, ctx=ctx, effective=b._effective_context_length, seed=a.seed, legs=legs, stopped=stop_why, secs=round(time.time() - t0, 1), requests=len(PROMPTS), thought_chars=len(thought), answer=answer[-6000:], thought_head=thought[:3000], thought_tail=thought[-6000:], files=made, studio_messages=steer[:40]))
    print("RUN", ctx, "stopped:", stop_why, "| requests", len(PROMPTS), "legs", len(legs), "events", len(calls), "thought", len(thought), "answer", len(answer), "files", {k: len(v) for k, v in made.items()}, flush=True)
    with open(a.out + f".trace_{ctx}.jsonl", "w") as f:
        for row in TRACE: f.write(json.dumps(dict(row, prompt_chars=len(json.dumps(row["messages"] or [])), messages=(row["messages"] or [])[-6:]), ensure_ascii=False) + "\n")
    for row in TRACE: print("REPLY", ctx, row["n"], "finish", row["finish"], "usage", row["usage"], "think", len(row["think"]), "text", len(row["text"]), "calls", [(q[0], len(q[1])) for q in row["calls"].values()], flush=True)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
b.unload_model(); os._exit(0)
