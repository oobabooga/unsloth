"""python recorded.py studio -p PORT: `unsloth studio`, where recorded model replies come first and then the model itself. Studio's own code is not changed.

SCENE_RECORDED names a file: {"run": id, "seed": n, "asked": text, "replies": [{"text", "calls", "finish", "usage"}]}. A request whose messages hold `asked` gets
the next recorded reply (there may be none: then only the seed is set) from a small server that speaks as llama-server does; when all are used, requests go to the real one, with the seed."""
import json, os, sys, threading, time
FILE = os.environ["SCENE_RECORDED"]
STATE = {"run": None, "served": 0, "after": 0}


def write(state):
    with open(FILE + ".served", "w") as f: json.dump(state, f)


def lines(r):
    def ev(delta, finish=None): return "data: " + json.dumps({"id": "chatcmpl-recorded", "object": "chat.completion.chunk", "created": int(time.time()), "model": "recorded", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"
    yield ev({"role": "assistant", "content": None})
    for k in range(0, len(r["text"]), 60): yield ev({"content": r["text"][k:k + 60]})
    for i, (name, args) in (r["calls"] or {}).items():
        yield ev({"tool_calls": [{"index": int(i), "id": f"call_rec{STATE['served']}", "type": "function", "function": {"name": name, "arguments": ""}}]})
        for k in range(0, len(args), 60): yield ev({"tool_calls": [{"index": int(i), "function": {"arguments": args[k:k + 60]}}]})
    yield ev({}, r["finish"])
    u = r["usage"]; yield "data: " + json.dumps({"choices": [], "usage": {**u, "total_tokens": u["prompt_tokens"] + u["completion_tokens"]}}) + "\n\ndata: [DONE]\n\n"


def hook(cls):
    import http.server
    todo = []

    class Server(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0)); r = todo.pop(0)
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for l in lines(r): self.wfile.write(l.encode())
    fake = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server); threading.Thread(target=fake.serve_forever, daemon=True).start()
    real = cls._stream_with_retry

    def stream(client, url, payload, *x, **k):
        try: plan = json.loads(open(FILE).read())
        except (OSError, ValueError): plan = {}
        if plan.get("asked") and url.endswith("/chat/completions") and any(plan["asked"][:80] in str(m.get("content")) for m in payload.get("messages") or []):
            if STATE["run"] != plan["run"]: STATE.update(run=plan["run"], served=0, after=0, first=None)
            if STATE["served"] < len(plan["replies"]):
                todo.append(plan["replies"][STATE["served"]]); STATE["served"] += 1; url = f"http://127.0.0.1:{fake.server_address[1]}/v1/chat/completions"
            else:
                STATE["after"] += 1
                if STATE["after"] == 1:  # what Studio sends after the recorded replies: the head of each message
                    STATE["first"] = [[m.get("role"), str(m.get("content"))[:160], len(str(m.get("content"))), bool(m.get("tool_calls"))] for m in payload["messages"]]
                payload = {**payload, "seed": plan["seed"]}
            write(STATE)
        return real(client, url, payload, *x, **k)
    cls._stream_with_retry = staticmethod(stream)


def wait():
    while True:
        for n, m in list(sys.modules.items()):
            c = getattr(m, "LlamaCppBackend", None) if n.endswith("inference.llama_cpp") else None
            if c is not None and hasattr(c, "_stream_with_retry"): hook(c); write({"hooked": n}); return
        time.sleep(0.5)


threading.Thread(target=wait, daemon=True).start()
if __name__ == "__main__":
    sys.path.pop(0); sys.argv[0] = "unsloth"
    from unsloth_cli import app
    app()
