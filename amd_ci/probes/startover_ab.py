"""Does an answer cut inside a closing tag go on where it stopped?  Raw llama-server, asked the way Studio goes on with an answer (its text as an open assistant message)."""
import argparse, concurrent.futures as cf, json, os, re, socket, subprocess, sys, threading, time, urllib.request
ap = argparse.ArgumentParser()
for n in ("repo", "file", "server", "tools", "samples", "key"): ap.add_argument("--" + n, required=True)
ap.add_argument("--out", default="out"); ap.add_argument("--slots", type=int, default=4); ap.add_argument("--per", type=int, default=8); ap.add_argument("--limit-min", type=float, default=90)
a = ap.parse_args(); T0 = time.time(); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(f"[{time.time()-T0:7.0f}s]", *x, flush=True)
from huggingface_hub import hf_hub_download
model = hf_hub_download(a.repo, a.file)
with socket.socket() as s_: s_.bind(("127.0.0.1", 0)); port = s_.getsockname()[1]
srv = subprocess.Popen([a.server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 8192), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def req(path, body): return urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800)
for _ in range(400):
    if srv.poll() is not None: print(open(f"{a.out}/server.log").read()[-3000:]); sys.exit("server died")
    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
    except Exception: time.sleep(2)
log("server up")
ASK = ["Write an HTML page with a table of 12 planets and moons: name, radius, distance. Only the HTML.",
       "Write an HTML invoice with 10 line items, totals and a footer. Only the HTML.",
       "Write an HTML page with a navigation list, three sections and a contact form. Only the HTML.",
       "Write an SVG drawing of a house with a garden, inside an HTML page. Only the HTML.",
       "Write a small XML catalogue of 8 books with author, title, year and price. Only the XML.",
       "Write an HTML page with a definition list of 10 cooking terms, each with an example in bold. Only the HTML."]
SAMPLING = {"temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.0, "cache_prompt": True}
def stream(body):
    out, finish = [], None
    for line in req("/v1/chat/completions", dict(body, stream=True, **SAMPLING)):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        for c in json.loads(line[6:]).get("choices") or ():
            if (c.get("delta") or {}).get("content"): out.append(c["delta"]["content"])
            finish = c.get("finish_reason") or finish
    return out, finish
OPEN = re.compile(r"</([A-Za-z0-9]*)$")
def write(i): return stream({"messages": [{"role": "user", "content": ASK[i]}], "max_tokens": 1500, "seed": i, "chat_template_kwargs": {"enable_thinking": False}})
rows, lock, f_out = [], threading.Lock(), open(f"{a.out}/rows.jsonl", "w")
def go_on(i, whole, cut, kind, think):
    if time.time() - T0 > a.limit_min * 60: return
    said = whole[:cut]
    got, _ = stream({"messages": [{"role": "user", "content": ASK[i]}, {"role": "assistant", "content": said}], "continue_final_message": True, "add_generation_prompt": False, "max_tokens": 48, "seed": cut, "chat_template_kwargs": {"enable_thinking": think}})
    new = "".join(got); m = OPEN.search(said); want = re.match(r"[A-Za-z0-9]*\s*>", whole[cut:])
    if m: ok = bool(want) and new.lower().startswith(want[0].lower())                      # the same tag is closed
    else: ok = not new.lstrip().startswith(said[-24:].lstrip()) and "<!doctype" not in new.lower()   # control: does not say its end again, does not start over
    row = dict(model=a.key, doc=i, cut=cut, kind=kind, arm="think" if think else "plain", ok=ok, said=said[-60:], want=whole[cut:cut + 40], new=new[:120])
    with lock: rows.append(row); f_out.write(json.dumps(row, ensure_ascii=False) + "\n"); f_out.flush()
def table():
    print("\narm    kind      right of cuts")
    for arm in ("plain", "think"):
        for kind in ("token", "inside", "control"):
            rs = [r for r in rows if r["arm"] == arm and r["kind"] == kind]
            if rs: print(f"{arm:6} {kind:8} {sum(r['ok'] for r in rs):4} of {len(rs)}", flush=True)
    for r in [r for r in rows if not r["ok"]][:14]: print(json.dumps(r, ensure_ascii=False)[:420])
try:
    with cf.ThreadPoolExecutor(a.slots) as ex:
        docs = list(ex.map(write, range(len(ASK)))); jobs = []
        for i, (parts, finish) in enumerate(docs):
            whole = "".join(parts); ends, n = set(), 0
            for p in parts: n += len(p); ends.add(n)
            tags = [m for m in re.finditer(r"</[A-Za-z0-9]+\s*>", whole)]
            real = [e for e in sorted(ends) if any(m.start() + 2 <= e < m.end() for m in tags)]          # where a token ended inside a closing tag: a real cut
            mid = [m.start() + k for m in tags for k in range(2, len(m[0])) if m.start() + k not in ends]  # the middle of a token: only a test can cut there
            free = [e for e in sorted(ends) if 200 < e < len(whole) - 100 and not any(m.start() <= e <= m.end() for m in tags)]
            pick = lambda xs: xs[:: max(1, len(xs) // a.per)][: a.per]
            log("doc", i, len(whole), "chars", len(parts), "parts", finish, "| cuts at tokens", len(real), "inside tokens", len(mid))
            jobs += [ex.submit(go_on, i, whole, c, k, t) for t in (False, True) for k, xs in (("token", real), ("inside", mid), ("control", free)) for c in pick(xs)]
        for j in cf.as_completed(jobs):
            if j.exception(): log("ERROR", repr(j.exception())[:300])
    table()
finally: srv.terminate()
log("DONE")
