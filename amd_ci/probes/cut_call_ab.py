"""How should a tool call the window cuts go on?  Raw llama-server; the call writes a file longer than the window.

Every arm starts with the same uncut run's prefix and differs only in what the prompt holds after each cut.
The file is scored by unit tests on every function in it.
"""
import argparse, concurrent.futures as cf, glob, json, os, random, re, subprocess, sys, tempfile, threading, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pool import F
ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="unsloth/Qwen3.5-4B-GGUF"); ap.add_argument("--file", default="Qwen3.5-4B-UD-Q4_K_XL.gguf"); ap.add_argument("--model", default=""); ap.add_argument("--server", default=""); ap.add_argument("--build", default="cuda12-portable")
ap.add_argument("--tools", required=True); ap.add_argument("--sizes", default="16,28"); ap.add_argument("--n", type=int, default=12); ap.add_argument("--windows", default="4096"); ap.add_argument("--total", type=int, default=12288)
ap.add_argument("--arms", default="chat,tail,headtail,outline,append"); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--limit-min", type=float, default=100); ap.add_argument("--out", default="out"); ap.add_argument("--ngl", default="99")
ap.add_argument("--port", type=int, default=18290); ap.add_argument("--threads", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); T0 = time.time(); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(f"[{time.time()-T0:7.0f}s]", *x, flush=True)
TOOLS = [t for t in json.load(open(a.tools))["at4k"] if t["function"]["name"] in ("edit_file", "python", "terminal")]
if not a.server:
    tag = "b13171-mix-036ab38"
    if not os.path.isdir("llama"):
        os.makedirs("llama"); subprocess.run(f"curl -fsSL --retry 4 'https://github.com/unslothai/llama.cpp/releases/download/{tag}/app-{tag}-linux-x64-{a.build}.tar.gz' | tar xz -C llama", shell=True, check=True)
    a.server = os.path.abspath(glob.glob("llama/**/llama-server", recursive=True)[0]); os.chmod(a.server, 0o755)
if a.model: model = a.model
else:
    from huggingface_hub import hf_hub_download
    model = hf_hub_download(a.repo, a.file)
if a.port == 0:
    import socket
    with socket.socket() as s_: s_.bind(("127.0.0.1", 0)); a.port = s_.getsockname()[1]
cmd = [a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * (a.total + 4096)), "-ngl", a.ngl, "--jinja", "--no-webui", "--no-warmup"] + (["-t", str(a.threads)] if a.threads else [])
srv = subprocess.Popen(cmd, stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=":".join([os.path.dirname(a.server)] + sorted({os.path.dirname(x) for x in glob.glob(sys.prefix + "/lib/python3*/site-packages/nvidia/*/lib/*.so*")}) + [os.environ.get("LD_LIBRARY_PATH", "")])))
def post(path, body, timeout=3600):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())
for _ in range(400):
    if srv.poll() is not None: print(open(f"{a.out}/server.log").read()[-3000:]); sys.exit("server died")
    try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3); break
    except Exception: time.sleep(2)
log("server up")
tok = lambda s: post("/tokenize", {"content": s, "add_special": False, "parse_special": True})["tokens"]
detok = lambda t: post("/detokenize", {"tokens": t})["content"] if t else ""
def render(msgs, gen=True): return post("/apply-template", {"messages": msgs, "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": gen})["prompt"]
MARK = "@@HERE@@"
def call(value): return {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "kit.py", "edits": [{"old_string": "", "new_string": value}]})}}]}
def opening(msgs):
    """The prompt up to where the file's text starts inside a call, and what closes that text."""
    whole = render(msgs + [call(MARK), {"role": "tool", "tool_call_id": "call_1", "name": "edit_file", "content": "ok"}], gen=False); base = render(msgs)
    before, after = whole.split(MARK, 1)
    # The template may open the reply differently (an empty thought) when it is asked for one.
    keep = os.path.commonprefix([base, before]); return base + before[len(keep):] if before.startswith(base) else before, after
probe = opening([{"role": "user", "content": "x"}]); END = '"' if probe[1].startswith('"') else re.match(r"\S+?(?=[,}\]\s])|\S+", probe[1]).group(0)
JSONISH = END == '"'; NL = "\\n" if JSONISH else "\n"; log("opening", repr(probe[0][-160:]), "| closes with", repr(probe[1][:40]), "| end", repr(END))
def value_of(raw):
    """(text, closed) of the file in what was generated after the opening."""
    if not JSONISH:
        i = raw.find(END); return (raw[:i] if i >= 0 else raw), i >= 0
    m = re.match(r'(?:[^"\\]|\\.)*', raw, re.S); body = m.group(0); closed = raw[m.end():m.end() + 1] == '"'
    for cut in range(0, 8):
        try: return json.loads('"' + (body[:-cut] if cut else body) + '"', strict=False), closed
        except Exception: continue
    return body, False
def call_text(msgs):
    """What the model itself writes up to the start of the file's text: the opening without the prompt."""
    before, _ = opening(msgs); base = render(msgs)
    return before[len(os.path.commonprefix([base, before])):] if before.startswith(base[:-40]) else None
def go_on(msgs, text, n, seed):
    """One chat request that continues a half-written call. Returns (the file's text after it, closed, finish)."""
    body = {"messages": msgs + [{"role": "assistant", "content": text}], "tools": TOOLS, "continue_final_message": True, "add_generation_prompt": False, "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": n, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); args, other, fin, usage = "", "", None, {}
    for line in urllib.request.urlopen(r, timeout=3600):
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]": continue
        d = json.loads(line[6:]); usage = d.get("usage") or usage
        for c in d.get("choices") or []:
            fin = c.get("finish_reason") or fin
            for tc in c["delta"].get("tool_calls") or []: args += (tc.get("function") or {}).get("arguments") or ""
            other += c["delta"].get("content") or ""
    stats.gen += usage.get("completion_tokens", 0); stats.prompt += usage.get("prompt_tokens", 0) - ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return args, other, fin, usage
stats = threading.local()
def gen(prompt, n, seed):
    if n <= 0: return [], False
    r = post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": seed, "return_tokens": True, "cache_prompt": True})
    stats.gen += len(r["tokens"]); stats.prompt += (r.get("timings") or {}).get("prompt_n", 0) or 0; return r["tokens"], r.get("stop_type") == "eos"
def from_line(text):
    i = text.find(NL, 0, 400); return text[i + len(NL):] if i >= 0 else text
def outline(text, budget):
    """Lines that open a block or stand at the left edge, the least indented first, as many as fit."""
    lines = text.split(NL); ind = [len(l) - len(l.lstrip(" ")) for l in lines]; picks = []
    for i, l in enumerate(lines):
        nxt = next((ind[j] for j in range(i + 1, min(len(lines), i + 4)) if lines[j].strip()), 0)
        if len(l.strip()) > 2 and (ind[i] == 0 or nxt > ind[i]): picks.append((ind[i], i))
    kept, left = set(), budget
    for _, i in sorted(picks):
        if len(lines[i]) + 2 > left: break
        kept.add(i); left -= len(lines[i]) + 2
    return NL.join(lines[i] for i in sorted(kept))
def _parses(text):
    try: json.loads(text); return True
    except Exception: return False
def run_arm(arm, msgs, first, W, seed):
    P = tok(opening(msgs)[0]); R = W - len(P); live, prompt, info = first[:R], P, dict(cuts=0, shown=[])
    used = len(live)
    if arm == "chat":
        # The harness joins argument characters, as Studio would: always JSON, whatever the template writes.
        text, closed = value_of(detok(live)); args = json.dumps({"path": "kit.py", "edits": [{"old_string": "", "new_string": text}]}, ensure_ascii=False)[:-4]; head = call_text(msgs)
        while not closed and used < a.total:
            info["cuts"] += 1; raw = detok(tok(text)) if not JSONISH else json.dumps(text, ensure_ascii=False)[1:-1]
            per = len(raw) / max(1, len(tok(raw))); shown = from_line(raw[-int(R // 2 * per):]); info["shown"].append(len(tok(shown)))
            new, other, fin, usage = go_on(msgs, head + shown, max(64, W - len(P) - len(tok(shown))), seed + info["cuts"])
            used += usage.get("completion_tokens", 0); info.setdefault("deltas", []).append([fin, len(new), new[:60], new[-60:], other[:80]])
            args += new
            m = re.search(r'"new_string":\s*"((?:[^"\\]|\\.)*)("?)', args, re.S); body, end = m.group(1), m.group(2)
            for cut in range(8):
                try: text = json.loads('"' + (body[:-cut] if cut else body) + '"', strict=False); break
                except Exception: continue
            closed = bool(end)
            if not new or (fin not in ("length", None) and not closed): break
        info["args_parse"] = bool(closed) and _parses(args)
        return (json.dumps(text, ensure_ascii=False)[1:-1] if JSONISH else text) + (END if closed else ""), info
    while True:
        raw = detok(live); _, closed = value_of(raw)
        if closed or used >= a.total: return raw, info
        if arm == "lines":
            # Back to the end of the last whole line: the model writes the unfinished one again.
            i = raw.rfind(NL)
            if i > 0 and len(raw) - i <= 400: raw = raw[:i]; live = tok(raw)
        info["cuts"] += 1; K = R // 2; per = len(raw) / max(1, len(live)); chars = int(K * per)
        if arm == "tail": shown = from_line(raw[-chars:]); prompt = P
        elif arm == "headtail": h = raw[:chars // 4]; shown = h[:h.rfind(NL) + len(NL)] + from_line(raw[-(chars - chars // 4):]); prompt = P
        elif arm in ("outline", "lines"):
            t = from_line(raw[-(chars - chars // 4):]); o = outline(raw[:len(raw) - len(t)], chars // 4); shown = (o + NL if o else "") + t; prompt = P
        elif arm == "append":
            text, _ = value_of(raw); lines = text.split("\n"); part = "\n".join(lines[:-1]); back = part[-chars:].split("\n", 1)[-1]
            # What the note would say, with the model already set on adding to the file.
            ex = [call("(first part of the file)"), {"role": "tool", "tool_call_id": "call_1", "name": "edit_file", "content": f"The reply ran out of room. The first {len(lines)-1} lines are saved in kit.py. They end with:\n{back}\n\nWrite the rest of kit.py, from the next line on, with edit_file."}]
            prompt = tok(opening(msgs + ex)[0]); shown = ""; cut_line = (json.dumps(part + "\n")[1:-1] if JSONISH else part + "\n"); live = tok(cut_line)
        s = tok(shown); info["shown"].append(len(s)); seg, done = gen(prompt + s, W - len(prompt) - len(s), seed + info["cuts"]); used += len(seg); live = live + seg
        if done and not value_of(detok(live))[1]: return detok(live), info
        if not seg: return raw, info
DRIVER = '''import json,sys
def raises(k,f,*a):
    try: f(*a)
    except k: return True
    except Exception: return False
    return False
src=open(sys.argv[1]).read(); names=json.loads(sys.argv[2]); checks=json.loads(sys.argv[3]); g={"raises":raises,"__name__":"kit"}; out={"syntax":True,"ran":True}
try: compile(src,"kit","exec")
except Exception as e: out.update(syntax=False,ran=False,err=repr(e)[:200])
if out["syntax"]:
    try: exec(compile(src,"kit","exec"),g)
    except BaseException as e: out.update(ran=False,err=repr(e)[:200])
g["raises"]=raises; ok=[]
for n in names:
    good=n in g
    for e,w in checks[n]:
        try: v=eval(e,g); v=json.loads(json.dumps(v)); good=good and v==json.loads(json.dumps(w))
        except BaseException: good=False
    ok.append(good)
out["ok"]=ok; r=g.get("REGISTRY"); out["registered"]=sum(n in r for n in names) if isinstance(r,dict) else 0
try: out["describe"]=set(names)<=set(g["describe"]())
except BaseException: out["describe"]=False
out["twice"]=sum(src.count("def "+n+"(")>1 for n in names); print("@@"+json.dumps(out))'''
def score(text, names):
    d = tempfile.mkdtemp(dir=a.out); open(d + "/kit.txt", "w").write(text); open(d + "/driver.py", "w").write(DRIVER)
    try:
        p = subprocess.run([sys.executable, "-I", d + "/driver.py", d + "/kit.txt", json.dumps(names), json.dumps({n: F[n]["checks"] for n in names})], capture_output=True, text=True, timeout=40, stdin=subprocess.DEVNULL)
        return json.loads(p.stdout.split("@@", 1)[1])
    except Exception as e: return dict(syntax=None, ran=False, ok=[False] * len(names), registered=0, describe=False, twice=0, err=repr(e)[:200])
def task(i, size):
    names = random.Random(1000 * size + i + 7919 * a.seed).sample(sorted(F), size)
    spec = "\n".join(f"{k}. {F[n]['sig']}: {F[n]['spec']}." for k, n in enumerate(names, 1))
    q = ('Write the Python module kit.py in one edit_file call. It starts with REGISTRY = {} and a decorator tool(name) that stores the decorated function in REGISTRY under that name and returns the function unchanged. '
         'Then come these functions in this order, each decorated with @tool("<its name>"), with type hints, a docstring of two or three sentences and a comment where a step is not obvious:\n' + spec +
         '\nLast comes describe(), which returns the sorted list of names in REGISTRY. Use only the standard library.')
    return names, [{"role": "user", "content": q}]
rows, lock, out_f = [], threading.Lock(), open(f"{a.out}/rows.jsonl", "w")
def save(r):
    with lock: rows.append(r); out_f.write(json.dumps(r) + "\n"); out_f.flush()
    log(r["arm"], r["W"], r["size"], r["i"], f"{sum(r['ok'])}/{r['size']}", "syntax", r["syntax"], "cuts", r["cuts"], "tokens", r["gen"], r.get("err", ""))
fulls = {}
def record(arm, W, size, i, names, raw, info, t):
    text, closed = value_of(raw); open(f"{a.out}/{arm}_{W}_{size}_{i}.py.txt", "w").write(text)
    save(dict(arm=arm, W=W, size=size, i=i, closed=closed, chars=len(text), gen=stats.gen, prompt=stats.prompt, secs=round(time.time() - t, 1), **info, **score(text, names)))
def do_full(i, size):
    names, msgs = task(i, size); stats.gen = stats.prompt = 0; t = time.time(); P = tok(opening(msgs)[0]); ids, done = gen(P, a.total, 3407 + i)
    raw = detok(ids); fulls[size, i] = (ids, len(P), value_of(raw)[1]); record("full", 0, size, i, names, raw, dict(cuts=0, P=len(P), n=len(ids)), t)
def do_arm(i, size, W, arm):
    if time.time() - T0 > a.limit_min * 60: return
    names, msgs = task(i, size); stats.gen = stats.prompt = 0; t = time.time(); raw, info = run_arm(arm, msgs, fulls[size, i][0], W, 3407 + i); record(arm, W, size, i, names, raw, info, t)
def pool(jobs):
    with cf.ThreadPoolExecutor(a.slots) as ex:
        for x in [ex.submit(*j) for j in jobs]:
            try: x.result()
            except Exception as e: log("ERROR", type(e).__name__, str(e)[:300], getattr(e, "read", lambda: b"")()[:300])
try:
    sizes = [int(s) for s in a.sizes.split(",")]; pool([(do_full, i, s) for s in sizes for i in range(a.n)])
    for W in map(int, a.windows.split(",")):
        cut = [(s, i) for (s, i), (ids, p, closed) in sorted(fulls.items()) if closed and p + len(ids) > W + 200]
        log(f"window {W}: {len(cut)} of {len(fulls)} files pass it"); pool([(do_arm, i, s, W, arm) for s, i in cut for arm in a.arms.split(",")])
        print(f"\nW={W}\n{'arm':9} size files  functions right  of  parses  closed  registered  twice  cuts  tokens  prompt")
        for s in sizes:
            ids = {i for z, i in cut if z == s}
            for arm in ["full"] + a.arms.split(","):
                rs = [r for r in rows if r["arm"] == arm and r["size"] == s and r["i"] in ids and r["W"] in (0, W)]
                if rs: m = len(rs); print(f"{arm:9} {s:4} {m:5} {sum(sum(r['ok']) for r in rs):12} {m*s:7} {sum(bool(r['syntax']) for r in rs):6} {sum(r['closed'] for r in rs):7} {sum(r['registered'] for r in rs):9} {sum(r['twice'] for r in rs):7} {sum(r['cuts'] for r in rs)/m:6.1f} {sum(r['gen'] for r in rs)/m:7.0f} {sum(r['prompt'] for r in rs)/m:7.0f}" + (f"  arguments parse {sum(bool(r.get('args_parse')) for r in rs)}" if arm == "chat" else ""), flush=True)
finally: srv.terminate()
log("DONE")
