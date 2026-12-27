"""Stands in for llama-server: the real one runs behind it, only a chat request is scripted. [pics=N] in the user's text -> N generate_image calls in one reply. Everything else reaches the real server."""
import http.server, itertools, json, os, re, signal, socket, subprocess, sys, threading, urllib.error, urllib.request
REAL = os.environ["R33T_REAL"]; a = sys.argv[1:]
if "--port" not in a or any(x in a for x in ("--help", "-h", "--version", "--list-devices")): os.execv(REAL, [REAL, *a])
i = a.index("--port"); port = int(a[i + 1]); s = socket.socket(); s.bind(("127.0.0.1", 0)); inner = s.getsockname()[1]; s.close(); b = list(a); b[i + 1] = str(inner)
child = subprocess.Popen([REAL, *b]); ids = itertools.count(1)
def bye(*_): child.terminate(); child.wait(20); os._exit(0)
signal.signal(signal.SIGTERM, bye); signal.signal(signal.SIGINT, bye); threading.Thread(target = lambda: (child.wait(), os._exit(child.returncode or 0)), daemon = True).start()
SCENES = ["a snowy forest path at dawn", "a meadow of spring flowers", "a sandy beach in bright summer sun", "a park full of orange autumn leaves"]
def script(body):
    m = body["messages"]; users = [x for x in m if x["role"] == "user"]; text = users[-1]["content"] if users else ""
    text = text if isinstance(text, str) else " ".join(p.get("text", "") for p in text); n = re.search(r"\[pics=(\d+) seed=(\d+)\]", text)
    if not n: return None
    if m[-1]["role"] == "user" and body.get("tools"): return [{"index": k, "id": f"call_{next(ids)}", "type": "function", "function": {"name": "generate_image", "arguments": json.dumps({"prompt": SCENES[k % 4], "width": 1024, "height": 1024, "seed": int(n[2]) + k})}} for k in range(int(n[1]))], ""
    return [], "Here you are."
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *_): pass
    def relay(self, data):
        q = urllib.request.Request(f"http://127.0.0.1:{inner}{self.path}", data, {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection")}, method = self.command)
        try: x = urllib.request.urlopen(q, timeout = 600); code = x.status
        except urllib.error.HTTPError as e: x, code = e, e.code
        except Exception: x, code = None, 503
        out = x.read() if x else b'{"error":{"message":"Loading model","code":503}}'
        self.send_response(code); self.send_header("Content-Type", (x.headers.get("Content-Type") if x else None) or "application/json"); self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
    def do_GET(self): self.relay(None)
    def do_POST(self):
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0)); got = None
        if "chat/completions" in self.path and "input_tokens" not in self.path: body = json.loads(data); got = script(body)
        if got is None: return self.relay(data)
        calls, text = got; done = {"finish_reason": "tool_calls" if calls else "stop"}; tim = {"prompt_n": 5, "prompt_ms": 1.0, "predicted_n": 5, "predicted_ms": 1.0, "cache_n": 0}; use = {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55}
        self.send_response(200); self.send_header("Content-Type", "text/event-stream" if body.get("stream") else "application/json"); self.send_header("Connection", "close"); self.end_headers(); self.close_connection = True
        if not body.get("stream"): self.wfile.write(json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": text, "tool_calls": calls}, **done}], "usage": use, "timings": tim}).encode()); return
        for x in [{"tool_calls": [c]} for c in calls] or [{"content": text}]: self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": x, "finish_reason": None}]}).encode() + b"\n\n")
        self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {}, **done}], "timings": tim, "usage": use}).encode() + b"\n\ndata: [DONE]\n\n")
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
