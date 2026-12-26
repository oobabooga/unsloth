"""long.py run BIN ARM SCEN WINDOW MODE OUT | cmp A.json B.json: one headless run against a scripted server, every request kept by message.
WINDOW: what the server holds. MODE: known (window in the config), unknown (local server, not in the config), remote (no local server, window in the config), remoteunk, anthropic (signed thoughts, window in the config)."""
import http.server, json, os, re, resource, shutil, subprocess, sys, threading, time, random, hashlib
W = os.path.dirname(os.path.abspath(__file__))
def tokens(t, dense):  # what a server would count: letters 4.3 a token, a digit 1
    d = len(re.findall(r"[0-9]", t)) if dense else 0; return int((len(t) - d) / 4.3) + d
def files(d, scen, step, n):
    R = random.Random(5); WORDS = "alpha beta gamma delta river stone cloud metal paper glass window field garden market signal bridge".split(); os.makedirs(d + "/src")
    for i in range(n):
        if scen == "digits": body = "".join(f"2025-{R.randrange(1,13):02d}-{R.randrange(1,29):02d},{R.randrange(10**5)},{R.randrange(10**4)}.{R.randrange(100):02d},{R.choice(WORDS)}\n" for _ in range(step // 32))
        else: body = "\n".join(" ".join(R.choice(WORDS) for _ in range(13)) for _ in range(step // 80)) + "\n"
        open(f"{d}/src/f{i}.txt", "w").write(f"file {i}\n" + body)
def script(scen, i, step):
    """calls of step i"""
    if scen in ("words", "digits"): return [("shell", {"command": f"cat src/f{i}.txt"})] if i % 3 else [("read_file", {"paths": [f"src/f{i}.txt"]})]
    if scen == "read": return [("read_file", {"paths": [f"src/f{i}.txt"]})]
    if scen == "big": return [("shell", {"command": f"cat src/f{i}.txt src/f{i}.txt src/f{i}.txt"})]
    if scen == "write": return [("write_file", {"path": f"out/o{i}.txt", "content": f"part {i} " + "word stone cloud " * (step // 17)})]
    if scen == "multi": return [("shell", {"command": f"cat src/f{i}.txt"}), ("read_file", {"paths": [f"src/f{i}.txt"]}), ("search_contents_by_grep", {"pattern": f"file {i}$", "path": "src"}), ("edit_file", {"path": f"src/f{i}.txt", "old_string": f"file {i}\n", "new_string": f"File {i}\n"})]
def run(binary, arm, scen, window, mode, out, fill=2.6, usage=True):
    binary = os.path.abspath(binary); truth = {"unk": 0}.get(window, window); step = max(1500, min(12000 if scen != "big" else 24000, truth // 12 * 4)); per = {"words": 1, "digits": 1.9, "read": 1, "big": 1.6, "write": 1, "multi": 1.9}[scen]; n = min(420, int(fill * truth / (step * per / 4.3)) + 1)
    root = f"{os.environ.get('TMPDIR','/tmp')}/ln_{arm}_{scen}_{window}_{mode}"; shutil.rmtree(root, ignore_errors=True); proj, ag = root + "/project", root + "/agent"; os.makedirs(proj); os.makedirs(ag); files(proj, scen, step, n)
    log, gets, st, lock = [], [], {"n": 0}, threading.Lock(); dense = scen == "digits"
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(s, *a): pass
        def js(s, o, c=200): b = json.dumps(o).encode(); s.send_response(c); s.send_header("Content-Type", "application/json"); s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b)
        def do_GET(s): gets.append([round(time.time() - T, 3), s.path]); s.js({"default_generation_settings": {"n_ctx": truth}, "total_slots": 1} if s.path.endswith("/props") else {"data": [{"id": "m", "owned_by": "llamacpp", "meta": {"n_ctx_train": 1 << 20, "n_ctx": truth}}]})
        def do_POST(s):
            raw = s.rfile.read(int(s.headers["Content-Length"])); t = round(time.time() - T, 3); q = json.loads(raw); an = "/messages" in s.path; ms = q["messages"]; sysm = json.dumps(q.get("system", "")); kind = "main" if q.get("tools") else "roll" if "CONVERSATION SUMMARY" in sysm + str(ms[0]["content"]) else "sum"
            text = sysm + json.dumps(q.get("tools", []), ensure_ascii=False) + "".join(json.dumps(m, ensure_ascii=False) for m in ms); pt = tokens(text, dense)
            rec = dict(kind=kind, t=t, bytes=len(raw), max=q.get("max_tokens"), pt=pt, msgs=[norm(json.dumps(m, sort_keys=True), root) for m in ([{"system": q.get("system")}, {"tools": q.get("tools")}] + ms)], rest=norm(json.dumps({k: v for k, v in q.items() if k not in ("messages", "tools", "system")}, sort_keys=True), root))
            with lock: log.append(rec)
            if pt >= truth: rec["http"] = 400; return s.js({"error": {"code": 400, "message": f"request ({pt} tokens) exceeds the available context size ({truth} tokens), try increasing it", "type": "exceed_context_size_error", "n_prompt_tokens": pt, "n_ctx": truth}} if not an else {"type": "error", "error": {"type": "invalid_request_error", "message": f"prompt is too long: {pt} tokens > {truth} maximum"}}, 400)
            think, say, calls = "", "", []
            if kind == "roll": say = "## CONVERSATION SUMMARY\nThe files were read one after the other.\n## DISCOVERIES FOR FUTURE STEPS\n- none seen"
            elif kind == "sum": say = "report text, nothing failed"
            else:
                i = st["n"]; st["n"] += 1; think = f"Step {i}. " + "I go on with the next file. " * 8
                if i < n: calls = script(scen, i, step)
                else: say = "All done."
            wrote = tokens(think + say + json.dumps(calls), dense) + 5; rec["wrote"] = wrote
            s.send_response(200); s.send_header("Content-Type", "text/event-stream"); s.end_headers(); o = s.wfile
            if an:
                def ev(k, **d): o.write(f"event: {k}\ndata: {json.dumps(dict(type=k, **d))}\n\n".encode())
                ev("message_start", message={"id": "x", "type": "message", "role": "assistant", "model": "m", "content": [], "stop_reason": None, "usage": {"input_tokens": pt, "output_tokens": 1}}); k = 0
                if think: ev("content_block_start", index=k, content_block={"type": "thinking", "thinking": "", "signature": ""}); ev("content_block_delta", index=k, delta={"type": "thinking_delta", "thinking": think}); ev("content_block_delta", index=k, delta={"type": "signature_delta", "signature": hashlib.sha1(think.encode()).hexdigest() * 8}); ev("content_block_stop", index=k); k += 1
                if say: ev("content_block_start", index=k, content_block={"type": "text", "text": ""}); ev("content_block_delta", index=k, delta={"type": "text_delta", "text": say}); ev("content_block_stop", index=k); k += 1
                for j, (f, a) in enumerate(calls): ev("content_block_start", index=k, content_block={"type": "tool_use", "id": f"toolu_{st['n']:04d}{j}", "name": f, "input": {}}); ev("content_block_delta", index=k, delta={"type": "input_json_delta", "partial_json": json.dumps(a)}); ev("content_block_stop", index=k); k += 1
                ev("message_delta", delta={"stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None}, usage={"output_tokens": wrote}); ev("message_stop")
            else:
                def ch(**d): o.write(b"data: " + json.dumps(dict(id="x", object="chat.completion.chunk", model="m", **d)).encode() + b"\n\n")
                if think: ch(choices=[{"index": 0, "delta": {"role": "assistant", "reasoning_content": think}, "finish_reason": None}])
                if say: ch(choices=[{"index": 0, "delta": {"content": say}, "finish_reason": None}])
                for j, (f, a) in enumerate(calls): ch(choices=[{"index": 0, "delta": {"tool_calls": [{"index": j, "id": f"call_{st['n']:04d}{j}", "type": "function", "function": {"name": f, "arguments": json.dumps(a)}}]}, "finish_reason": None}])
                ch(choices=[{"index": 0, "delta": {}, "finish_reason": "tool_calls" if calls else "stop"}]); usage and ch(choices=[], usage={"prompt_tokens": pt, "completion_tokens": wrote, "total_tokens": pt + wrote}); o.write(b"data: [DONE]\n\n")
    class V(http.server.ThreadingHTTPServer): daemon_threads = True; request_queue_size = 64
    v = V(("127.0.0.1", 0), H); threading.Thread(target=v.serve_forever, daemon=True).start()
    m = {"name": "m", "input": ["text"], "reasoning": True}
    if mode in ("known", "remote", "anthropic"): m["limit"] = {"context": truth}
    far = mode in ("remote", "remoteunk", "anthropic"); base = ("http://api.example.com" if far else f"http://127.0.0.1:{v.server_port}") + ("/v1" if mode != "anthropic" else "")
    json.dump({"defaultProvider": "p", "defaultModel": "m"}, open(ag + "/settings.json", "w")); json.dump({"providers": {"p": {"name": "P", "baseUrl": base, "api": "anthropic-messages" if mode == "anthropic" else "openai-chat-completions", "auth": "none", "models": {"m": m}}}}, open(ag + "/models.json", "w"))
    env = {"HOME": root, "PATH": os.environ["PATH"], "MIMIR_CODING_AGENT_DIR": ag, "MIMIR_MODELS_PATH": ag + "/none.json", "MIMIR_DISABLE_MODELS_FETCH": "1"}; env.update({k: f"http://127.0.0.1:{v.server_port}" for k in ("HTTP_PROXY", "http_proxy")} if far else {"NO_PROXY": "127.0.0.1"})
    T = time.time(); p = subprocess.Popen([binary, "run", "--no-approve", "--output", "jsonl", "Read all files one after the other."], cwd=proj, env=env, stdin=subprocess.DEVNULL, stdout=open(root + "/o", "w"), stderr=open(root + "/e", "w"))
    _, code, ru = os.wait4(p.pid, 0); o = open(root + "/o").read(); err = open(root + "/e").read()[-400:]
    row = dict(arm=arm, scen=scen, window=window, mode=mode, n=n, step=step, rc=os.waitstatus_to_exitcode(code), done=st["n"], secs=round(time.time() - T, 2), cpu=round(ru.ru_utime + ru.ru_stime, 2), rss_mb=ru.ru_maxrss // 1024, gets=gets, compactions=len(re.findall(r'"phase":"[Aa]pplied"', o)), skipped=len(re.findall(r'"phase":"[Ss]kipped"', o)), err=err, out_kb=len(o)//1024, disk_kb=sum(os.path.getsize(os.path.join(a,f)) for a,_,x in os.walk(ag) for f in x)//1024, log=log)
    json.dump(row, open(out, "w")); v.shutdown(); shutil.rmtree(root, ignore_errors=True)
    print({k: x for k, x in row.items() if k not in ("log", "gets", "err")}, "main", sum(r["kind"] == "main" for r in log), "other", sum(r["kind"] != "main" for r in log), "400", sum("http" in r for r in log), err[:200], flush=True)
def norm(t, root): t = t.replace(root, "ROOT"); t = re.sub(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", "UUID", t); t = re.sub(r"session_[0-9a-zA-Z_-]+", "SESSION", t); return re.sub(r"(\d+(\.\d+)?) ?(ms|s|seconds)\b", "TIME", t)
if __name__ == "__main__" and sys.argv[1] == "run": run(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6], sys.argv[7], *(map(float, sys.argv[8:9])))
