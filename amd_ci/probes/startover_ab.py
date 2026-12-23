"""How often does a model stop by itself with a thought and no answer, in a window with plenty of room?  Raw llama-server, asked as a chat asks."""
import argparse, concurrent.futures as cf, json, os, re, socket, subprocess, sys, threading, time, urllib.request
ap = argparse.ArgumentParser()
for n in ("repo", "file", "server", "tools", "samples", "key"): ap.add_argument("--" + n, required=True)
ap.add_argument("--out", default="out"); ap.add_argument("--slots", type=int, default=3); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--limit-min", type=float, default=95); ap.add_argument("--max", type=int, default=30000)
a = ap.parse_args(); T0 = time.time(); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(f"[{time.time()-T0:7.0f}s]", *x, flush=True)
from huggingface_hub import hf_hub_download
m = re.search(r"-00001-of-(\d+)\.gguf$", a.file)
for k in range(2, int(m[1]) + 1) if m else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{k:05d}-of-"))
model = hf_hub_download(a.repo, a.file)
with socket.socket() as s_: s_.bind(("127.0.0.1", 0)); port = s_.getsockname()[1]
srv = subprocess.Popen([a.server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 65536), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def req(path, body): return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=5400)
for _ in range(900):
    if srv.poll() is not None: print(open(f"{a.out}/server.log").read()[-3000:]); sys.exit("server died")
    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
    except Exception: time.sleep(2)
log("server up")
ASK = ["Create a Flappy Bird game in one HTML file.", "Create an invoice page for a bakery in HTML with a table, totals and a print button.", "Write a Snake game in one HTML file, with a score and a restart button.",
       "Write a Python module with a class for a bank account, with tests.", "Plan a five-day trip to Lisbon for a family with two small children, with times and costs.", "Explain how a transformer language model works to a curious teenager, with an example.",
       "Write a short story of about 800 words about a lighthouse keeper who finds a letter.", "Design a database schema for a library with loans, reservations and fines, as SQL.", "Compare three ways to heat an old house, with costs over ten years.",
       "Write a regular expression that matches valid IPv4 addresses and explain each part, then test it on ten strings in your head.", "Three people share a taxi: A leaves after 4 km, B after 7 km, C after 12 km. The ride costs 2.50 plus 1.80 per km. Find a fair split and justify it.",
       "Make an SVG of a bicycle and explain how you placed the parts."]
rows, lock, f_out = [], threading.Lock(), open(f"{a.out}/rows.jsonl", "w")
def one(i, seed):
    if time.time() - T0 > a.limit_min * 60: return
    think = text = ""; finish = None; usage = {}
    body = {"messages": [{"role": "user", "content": ASK[i]}], "max_tokens": a.max, "seed": 100 * seed + i, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"}}
    for line in req("/v1/chat/completions", body):
        line = line.decode().strip()
        if not line.startswith("data: {"): continue
        e = json.loads(line[6:]); usage = e.get("usage") or usage
        for c in e.get("choices") or ():
            d = c.get("delta") or {}; think += d.get("reasoning_content") or ""; text += d.get("content") or ""; finish = c.get("finish_reason") or finish
    bare = finish == "stop" and bool(think.strip()) and not text.strip()
    html = "<html" in (text or think).lower(); whole = (not html) or "</html>" in (text or think).lower()
    row = dict(model=a.key, kind="bare" if bare else str(finish), arm="stop", ok=not bare, ask=i, seed=seed, finish=finish, tokens=usage.get("completion_tokens"), think=len(think), text=len(text), whole=whole, think_tail=think[-700:], text_head=text[:200], text_tail=text[-200:])
    with lock: rows.append(row); f_out.write(json.dumps(row, ensure_ascii=False) + "\n"); f_out.flush(); log(i, seed, finish, "tokens", usage.get("completion_tokens"), "think", len(think), "text", len(text), "BARE" if bare else "")
try:
    with cf.ThreadPoolExecutor(a.slots) as ex:
        for j in cf.as_completed([ex.submit(one, i, s) for s in range(1, a.seeds + 1) for i in range(len(ASK))]):
            if j.exception(): log("ERROR", repr(j.exception())[:300])
finally: srv.terminate()
n = len(rows); print(f"replies {n}, a thought and no answer {sum(r['kind'] == 'bare' for r in rows)}, cut by length {sum(r['finish'] == 'length' for r in rows)}, page not closed {sum(not r['whole'] for r in rows)}"); log("DONE")
