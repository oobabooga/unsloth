#!/usr/bin/env python3
"""Probe: a notice in the middle of a tool run, through THIS checkout's own tool loop and a real model. A small relay before llama-server answers ONE request itself (a repeated call, an unknown tool, or an announcement); all else is the model's."""
import argparse, collections, json, os, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--ctx", type=int, default=32768); ap.add_argument("--think", default="0,1"); ap.add_argument("--reads", type=int, default=8); ap.add_argument("--at", type=int, default=5); ap.add_argument("--child", default=""); ap.add_argument("--limit-min", type=float, default=60)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); rows = []; logs = []; pin = pin_llama_cpp(); n = len(a.models.split(","))
    for i, m in enumerate(a.models.split(",")):
        home = a.out.resolve().parent / f"loophome_{a.state}_{i}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        f = a.out.resolve().parent / f"loop_{a.state}_{i}.json"; left = (a.limit_min - (time.time() - T0) / 60) / (n - i)
        cmd = [sys.executable, __file__, "--child", "1", "--out", str(f), "--models", m, "--limit-min", str(left)] + [x for k in ("state", "checkout", "seeds", "ctx", "think", "reads", "at") for x in ("--" + k, str(getattr(a, k)))]
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(x[:600] for x in p.stdout.splitlines() if x.startswith(("LOADED", "TREE", "BUDGET", "ROW", "ERR")))[-60000:], flush=True)
        if p.returncode: print(p.stdout[-3000:])
        logs.append(f"{m} rc {p.returncode}"); rows += json.loads(f.read_text()) if f.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows), indent=1)); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
repo, file = a.models.split(":"); path = hf_hub_download(repo, file); rows = []; b = R.get_llama_cpp_backend(); print("TREE", L_.__file__)
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), flush=True); assert ok
REAL = b._port; S = dict(n=0, at=-1, step=None, seen=[])
class Relay(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *x): pass
    def go(self, method):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)); chat = method == "POST" and self.path == "/v1/chat/completions"
        if chat:
            S["n"] += 1
            if S["n"] == S["at"]:
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers(); d = S["step"]
                for delta, fin in ((d, None), ({}, "tool_calls" if d.get("tool_calls") else "stop")): self.wfile.write(("data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n"); return
        head = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        with httpx.Client(timeout=900) as c, c.stream(method, f"http://127.0.0.1:{REAL}{self.path}", content=body, headers=head) as r:
            self.send_response(r.status_code); self.send_header("Content-Type", r.headers.get("content-type", "application/json")); self.end_headers(); tail = b""
            try:
                for x in r.iter_raw(): self.wfile.write(x); self.wfile.flush(); tail = (tail + x)[-8000:]
            except (BrokenPipeError, ConnectionResetError): return
        if chat:
            v = [re.findall(rf'"{k}":\s*([\d.]+)'.encode(), tail) for k in ("cache_n", "prompt_n", "prompt_ms")]
            S["seen"].append((S["n"], *[float((x or [b"-1"])[-1]) for x in v]))
    def do_GET(self): self.go("GET")
    def do_POST(self): self.go("POST")
relay = ThreadingHTTPServer(("127.0.0.1", 0), Relay); threading.Thread(target=relay.serve_forever, daemon=True).start(); b._port = relay.server_address[1]
code = lambda k, s: f"Q{(k * 7919 + s * 131 + 1234) % 9000 + 1000}"
def log(k, s): return "\n".join([f"2026-12-20 04:{i // 60:02}:{i % 60:02} job-{k} worker finished step {i * 7 + k} without errors" for i in range(20)] + [f"ALERT disk {code(k, s)} is failing"])
TOOLS = [t for t in T_.ALL_TOOLS if t["function"]["name"] in ("terminal", "web_search")]; now = [0]
real = T_.execute_tool
import functools
@functools.wraps(real)
def execute(name, arguments, *x, **k):
    m = re.search(r"(\d+)\.log", str(arguments)); q = str(arguments.get("query") or "")
    if name == "web_search": return f"Title: Notes on {q}\nURL: https://example.org/{abs(hash(q)) % 99}\nSnippet: Read the logs with cat."
    return "\n".join(log(int(i), now[0]) for i in dict.fromkeys(re.findall(r"(\d+)\.log", str(arguments)))) if m else "Error: only cat logs/N.log is possible here."
T_.execute_tool = execute
call = lambda name, args: {"tool_calls": [{"index": 0, "id": "scripted1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
# The search is repeated, as a shell command may run again.
STEPS = {"the same search again": call("web_search", {"query": "how to read logs"}), "an unknown tool": call("open_file", {"path": "logs/5.log"}), "a call only announced": {"content": "I will now read the next log file."}}
for seed in range(1, a.seeds + 1):
    for think in map(int, a.think.split(",")):
        if think and not getattr(b, "_supports_reasoning", False): continue
        for case, step in STEPS.items():
            if time.time() - T0 > a.limit_min * 60: print("BUDGET at seed", seed); break
            now[0] = seed; S.update(n=0, at=a.at + 1, step=step, seen=[]); answer, calls, err = "", 0, ""; stop = threading.Event(); timer = threading.Timer(400, stop.set); timer.start(); t0 = time.time()
            ask = f"First search the web once for: how to read logs. Then read logs/1.log to logs/{a.reads}.log with the terminal, one command per step: cat logs/1.log , then cat logs/2.log and so on. Every log names one failing disk. When you have read all {a.reads}, list the failing disk of every log."
            try:
                for e in b.generate_chat_completion_with_tools(messages=[{"role": "user", "content": ask}], tools=TOOLS, session_id=f"loop-{seed}-{think}-{case[:9]}", temperature=0.6, seed=seed, max_tool_iterations=40, permission_mode="off", bypass_permissions=True, enable_thinking=bool(think), nudge_tool_calls=True, context_overflow="truncate_oldest", cancel_event=stop):
                    if e.get("type") == "content": answer = e.get("text") or ""
                    elif e.get("type") == "tool_end": calls += 1
            except Exception as x: err = repr(x)[:300]; print("ERR", err)
            timer.cancel(); after = next((x for x in S["seen"] if x[0] > S["at"]), None); before = [x for x in S["seen"] if x[0] < S["at"]][-1:]
            rows.append(dict(model=repo, case=case, think=think, seed=seed, right=sum(code(k, seed) in answer for k in range(1, a.reads + 1)), of=a.reads, calls=calls, rounds=S["n"], hit=S["n"] >= S["at"], held=int(before[0][1] + before[0][2]) if before else None, kept=int(after[1]) if after else None, read=int(after[2]) if after else None, read_ms=after[3] if after else None, read_all=int(sum(x[2] for x in S["seen"])), secs=round(time.time() - t0, 1), stopped=stop.is_set(), error=err, answer=answer[-300:])); print("ROW", json.dumps(rows[-1])[:560], flush=True); a.out.write_text(json.dumps(rows))
b._port = REAL; b.unload_model(); os._exit(0)
