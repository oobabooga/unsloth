"""A page came back in part: does the model read on? Only the notice that ends the part differs. Raw llama-server, one reply per case, checked by code."""
import argparse, collections, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--tools", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--ngl", default="99")
ap.add_argument("--arms", default=""); ap.add_argument("--think", default="0,1"); ap.add_argument("--only", default=""); ap.add_argument("--port", type=int, default=18190); ap.add_argument("--limit-min", type=float, default=100)
a = ap.parse_args(); T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
NOTICES = {
 "today": lambda u, s, e, n: ("", f'\n\n... (truncated, {n} chars total. To read the rest, call web_search again with the same url and "start": {e}.)'),
 "share": lambda u, s, e, n: ("", f'\n\n... (this is {100 * (e - s) // n}% of the page, characters {s} to {e} of {n}. The other {100 - 100 * e // n}% after it is unread. To read on, call web_search again with the same url and "start": {e}.)'),
 "goes_on": lambda u, s, e, n: ("", f'\n\n[The page goes on here: {n - e} of its {n} characters are still unread, and an answer from the part above can miss what they say. Next part: web_search with the same url and "start": {e}]'),
 "header": lambda u, s, e, n: (f"[Part {s // (e - s) + 1} of about {-(-n // (e - s))} of this page]\n", NOTICES["today"](u, s, e, n)[1]),
 "call": lambda u, s, e, n: ("", f'\n\n... (the page continues, {n - e} of {n} characters are unread. To read on, call web_search with {json.dumps({"url": u, "start": e})})'),
 "no_total": lambda u, s, e, n: ("", f'\n\n... (truncated. To read the rest, call web_search again with the same url and "start": {e}.)'),
 "percent": lambda u, s, e, n: ("", f'\n\n... (truncated, {max(1, 100 * e // n)}% of the page read so far. To read the rest, call web_search again with the same url and "start": {e}.)'),
 "range": lambda u, s, e, n: ("", f'\n\n... (truncated, this was characters {s} to {e} of {n}. To read the rest, call web_search again with the same url and "start": {e}.)'),
 "start_first": lambda u, s, e, n: ("", f'\n\n... (truncated. To read the rest, call web_search again with the same url and "start": {e}. The page has {n} chars in total.)'),
 "short": lambda u, s, e, n: ("", f'\n\n[{n - e} more characters. Continue: web_search {json.dumps({"url": u, "start": e})}]'),
}
def part(call, url, body, start, size, arm):
    end = min(len(body), start + size); cut = body.rfind("\n", start, end); end = cut if cut > start and end < len(body) else end
    top, tail = NOTICES[arm](url, start, end, len(body)); args = {"url": url, **({"start": start} if start else {})}
    return end, [{"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{call}", "type": "function", "function": {"name": "web_search", "arguments": json.dumps(args)}}]},
                 {"role": "tool", "tool_call_id": f"call_{call}", "name": "web_search", "content": top + body[start:end] + tail}]
def cases():
    data = json.load(open(os.path.join(HERE, "meetings.json"), encoding="utf-8")); U = "https://example.org/minutes/2026-11"; out = {}
    from p0_evidence_trace import fixture
    seen = set(); picked = [q for q in data["questions"] if not (q["text"] in seen or seen.add(q["text"]))][:12]
    for n, q in enumerate(picked):
        text = data["texts"][q["text"]]; says = {"end": f"Read the minutes of a meeting at {U} to the end. Then answer in one paragraph: {q['q']}", "sum": f"Summarise {U} for me.", "ask": f"{q['q']} The minutes of the meeting are at {U} ."}
        for how, say in says.items():
            out[f"{how}, first part|{n}"] = (say, U, text, 1, 4500, True); out[f"{how}, second part|{n}"] = (say, U, text, 2, 4500, True); out[f"{how}, first long part|{n}"] = (say, U, text, 1, 16000, True)
    page, facts = fixture(30000); A = "https://example.org/awards"
    for n in range(10):
        c, w = facts[int(len(facts) * (0.4 + 0.05 * n))]; out[f"fact not there yet|{n}"] = (f"What won {c} at the awards? The full list is at {A} .", A, page, 1, 4500, True)
        c, w = facts[n]; out[f"fact already there|{n}"] = (f"What won {c} at the awards? The full list is at {A} .", A, page, 1, 4500, False)
    return out
C = cases(); ARMS = a.arms.split(",") if a.arms else list(NOTICES); SET = json.load(open(a.tools))["today"]
from huggingface_hub import hf_hub_download
os.makedirs(a.out, exist_ok=True)
parts = re.search(r"-00001-of-(\d{5})", a.file)
for i in range(2, int(parts[1]) + 1) if parts else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{i:05d}-of-"))
model = a.file if os.path.exists(a.file) else hf_hub_download(a.repo, a.file)
srv = subprocess.Popen([a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 12288), "-ngl", a.ngl, "--jinja", "--no-webui", "--no-warmup"],
                       stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=1800).read())
try:
    for _ in range(400):
        if srv.poll() is not None: sys.exit("server died\n" + open(f"{a.out}/server.log").read()[-3000:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3); break
        except Exception: time.sleep(2)
    def run(job):
        seed, think, name, arm = job
        if time.time() - T0 > a.limit_min * 60: return None
        say, url, body, parts, size, _ = C[name]; msgs = [{"role": "system", "content": SET["system"]}, {"role": "user", "content": say}]; at = 0
        for k in range(parts): at, more = part(k, url, body, at, size, arm); msgs += more
        body = {"messages": msgs, "tools": SET["tools"], "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed, "max_tokens": 1500 if think else 220, "chat_template_kwargs": {"enable_thinking": bool(think)}}
        t = time.time()
        try: m = post("/v1/chat/completions", body); err = None
        except Exception as e: m, err = None, f"{type(e).__name__}: {e} {getattr(e, 'read', lambda: b'')()[:300]}"
        did, text, calls = "error", "", []
        if m:
            msg = m["choices"][0]["message"]; text = msg.get("content") or ""; did = "answers" if text.strip() else "nothing"
            for c in msg.get("tool_calls") or []:
                try: args = json.loads(c["function"]["arguments"] or "{}")
                except Exception: args = {}
                calls.append((c["function"]["name"], args)); mine = c["function"]["name"] == "web_search" and args.get("url") == url
                try: right = mine and int(args.get("start") or 0) == at
                except Exception: right = False
                if did != "reads on": did = "reads on" if right else "wrong place" if mine else "another call"
        return dict(name=name.split("|")[0], case=name, arm=arm, seed=seed, think=think, did=did, calls=str(calls)[:300], text=text[:160], prompt=m and m["usage"]["prompt_tokens"], gen=m and m["usage"]["completion_tokens"], s=round(time.time() - t, 1), err=err)
    jobs = [(s, int(th), n, arm) for s in range(a.seeds) for th in a.think.split(",") for n in C for arm in ARMS]
    rows = []
    with cf.ThreadPoolExecutor(a.slots) as ex, open(f"{a.out}/rows.jsonl", "w") as f:
        for r in ex.map(run, jobs):
            if r: rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
finally:
    srv.terminate()
print(f"{len(rows)} of {len(jobs)} replies in {time.time()-T0:.0f}s; errors {sum(bool(r['err']) for r in rows)}")
for r in [r for r in rows if r["err"]][:3]: print("ERR", r["err"][:300])
