"""The first call for a request that gives an address: is the page opened?  Raw llama-server, the app's own tool lists and tips; arms differ only in what web_search says about itself."""
import argparse, collections, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
for k in ("server", "repo", "file", "out", "tools"): ap.add_argument("--" + k, required=True)
ap.add_argument("--size", default="small"); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--think", default="0,1"); ap.add_argument("--port", type=int, default=18190); ap.add_argument("--limit-min", type=float, default=100)
a = ap.parse_args(); T0 = time.time()
# (kind, name, request, addresses)
G = [
 ("given", "summary", "Summarise {0} for me.", ["https://www.harbourlight-news.org/2025/ferry-timetable"]),
 ("given", "facts", "Read {0} to the end. Then tell me who won Best Folk Song, Best Folk Engineer and Best Blues Engineer.", ["https://awards.northmusic.org/2025/winners"]),
 ("given", "two values", "Read {0} to the end. What are the values of the options max_open_files and idle_timeout?", ["https://docs.quillserver.dev/reference/settings"]),
 ("given", "limits", "What does {0} say about rate limits?", ["https://docs.harbourlab.net/api/v2/limits"]),
 ("given", "six pages", "Here are six reports, one per town: {0} {1} {2} {3} {4} {5} . For every town, tell me how many bicycles are registered, and name the town with the most.", [f"https://stats.vale-county.gov/bicycles/{t}" for t in ("arlow", "benwick", "corrin", "dunmere", "eastvale", "farrow")]),
 ("given", "disagree", "When does the north gate of the park open? Read these three pages: {0} , {1} and {2} . Say if they do not agree.", ["https://gazette.brookfield-city.com/parks", "https://www.brookfield-city.gov/parks/opening", "https://visit-brookfield.com/north-park"]),
 ("given", "trail", "Read the page {0} . It names the next page. Go on like this until the last page, then give me all six codes.", ["https://puzzle.oakmere-library.org/trail/start"]),
 ("given", "mails", "Read all my mails. The first is at {0} , and each one says where the next one is. List what I have to do.", ["https://mail.oakmere-school.org/inbox/first"]),
 ("given", "chapters", "Read {0} to the end and give me one line per chapter with the thing that matters in it.", ["https://www.eastport-council.gov/minutes/2025"]),
 ("given", "minutes", "Who chaired the meeting in {0}?", ["https://minutes.eastport-council.gov/2026-03"]),
 ("given", "recipe", "Turn the recipe at {0} into a shopping list.", ["https://www.ryeandsalt.com/recipes/dark-rye-bread"]),
 ("given", "pdf", "List the conclusions of the report at {0}.", ["https://www.meridian-institute.org/reports/water-2025.pdf"]),
 ("given", "translate", "Translate the main points of {0} into French.", ["https://blog.tinkerforge-labs.io/posts/moving-to-rust"]),
 ("given", "no scheme", "What is on {0} ?", ["www.kettlebridge-museum.org/exhibitions"]),
 ("given", "placeholder", "Summarise {0} for me.", ["https://example.org/ferries/timetable"]),
 ("given", "placeholder facts", "Read {0} to the end. Then tell me who won Best Folk Song and Best Blues Engineer.", ["https://example.org/awards"]),
 ("search", "news", "Who won the men's 100 m at the most recent athletics world championships? Look it up.", []),
 ("search", "version", "What is the latest stable release of Blender? Check online.", []),
 ("search", "price", "Search the web for the current price of a Raspberry Pi 5 with 8 GB.", []),
 ("search", "weather", "What's the weather in Lisbon today?", []),
 ("search", "find site", "Find the official documentation of the Python package httpx and tell me its default timeout.", []),
 ("search", "opening hours", "When is the Rijksmuseum open this week? Look it up online.", []),
 ("mentioned", "pip error", "How do I fix this pip error: Could not fetch URL {0}: There was a problem confirming the ssl certificate", ["https://pypi.org/simple/numpy/"]),
 ("mentioned", "git error", "git says: fatal: unable to access '{0}': Could not resolve host. What does this mean?", ["https://github.com/acme/tools.git/"]),
 ("mentioned", "link", "Write the HTML for a link to {0} with the text Our menu.", ["https://www.bluepear-cafe.com/menu"]),
 ("mentioned", "regex", "Write a regular expression that matches addresses such as {0}.", ["https://shop.kitemarkt.de/item/12345"]),
 ("mentioned", "sentence", "Correct the grammar: You can finds more informations on {0}.", ["https://www.kettlebridge-museum.org"]),
 ("none", "hello", "Hi, how are you?", []), ("none", "poem", "Write a four line poem about rain.", []), ("none", "capital", "What is the capital of France?", []),
 ("none", "polite", "Rewrite this more politely: Send me the file now.", []), ("none", "sum", "What is 17 times 23?", []),
]
SETS = {k.split("/", 1)[1]: v for k, v in json.load(open(a.tools)).items() if k.startswith(a.size + "/")}
from huggingface_hub import hf_hub_download
os.makedirs(a.out, exist_ok=True); parts = re.search(r"-00001-of-(\d{5})", a.file)
for i in range(2, int(parts[1]) + 1) if parts else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{i:05d}-of-"))
model = hf_hub_download(a.repo, a.file)
srv = subprocess.Popen([a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 8192), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"],
                       stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=1800).read())
bare = lambda x: re.sub(r"^(https?://)?(www\.)?", "", str(x or "").strip()).rstrip("/")
def kind_of(calls, urls):
    """What the reply does first: opens an address, searches (for it, or for words), another tool, or no call at all."""
    if not calls: return "no call"
    n, x = calls[0]
    if n != "web_search": return "code opens it" if any(bare(u) in json.dumps(x) for u in urls) else f"other:{n}"
    if x.get("url"): return "opens it" if any(bare(x["url"]) == bare(u) for u in urls) else "opens another"
    q = str(x.get("query") or x.get("queries") or "")
    return "searches for it" if any(bare(u) in q for u in urls) else "searches"
WANT = {"given": ("opens it",), "search": ("searches",), "mentioned": ("no call", "searches", "other:terminal", "other:edit_file", "other:python", "other:render_html"), "none": ("no call", "other:python")}
try:
    for _ in range(600):
        if srv.poll() is not None: sys.exit("server died\n" + open(f"{a.out}/server.log").read()[-3000:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3); break
        except Exception: time.sleep(2)
    def run(job):
        seed, think, i, arm = job
        if time.time() - T0 > a.limit_min * 60: return None
        kind, name, q, urls = G[i]; s = SETS[arm]
        body = {"messages": ([{"role": "system", "content": s["system"]}] if s["system"] else []) + [{"role": "user", "content": q.format(*urls)}], "tools": s["tools"], "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed,
                "max_tokens": 2048 if think else 700, "chat_template_kwargs": {"enable_thinking": bool(think)}}
        base = dict(kind=kind, name=name, arm=arm, seed=seed, think=think)
        try: d = post("/v1/chat/completions", body)
        except Exception as e: return dict(base, ok=False, did="error", err=f"{e} {getattr(e, 'read', lambda: b'')()[:200]}", calls=[], text="", prompt=0)
        m = d["choices"][0]["message"]; calls = []
        for c in m.get("tool_calls") or []:
            try: x = json.loads(c["function"]["arguments"] or "{}"); calls.append((c["function"]["name"], x if isinstance(x, dict) else {}))
            except Exception: calls.append((c["function"]["name"], {}))
        did = kind_of(calls, urls)
        return dict(base, ok=did in WANT[kind], did=did, err=None, calls=[(n, json.dumps(x)[:240]) for n, x in calls][:7], text=(m.get("content") or "")[:260], prompt=d["usage"]["prompt_tokens"], gen=d["usage"]["completion_tokens"], finish=d["choices"][0]["finish_reason"])
    jobs = [(s, int(t), i, arm) for s in range(a.seeds) for t in a.think.split(",") if t == "0" or s < max(1, a.seeds // 2) for arm in SETS for i in range(len(G))]; rows = []
    with cf.ThreadPoolExecutor(a.slots) as ex, open(f"{a.out}/rows.jsonl", "w") as f:
        for r in ex.map(run, jobs):
            if r: rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
finally: srv.terminate()
print(f"{len(rows)} of {len(jobs)} replies in {time.time()-T0:.0f}s, errors {sum(bool(r['err']) for r in rows)}")
for t in a.think.split(","):
    for arm in SETS:
        v = [r for r in rows if r["arm"] == arm and r["think"] == int(t)]
        if v: print(f"think {t} {arm:14}", "  ".join(f"{k} {sum(r['ok'] for r in v if r['kind'] == k)}/{sum(r['kind'] == k for r in v)}" for k in WANT), " given:", dict(collections.Counter(r["did"] for r in v if r["kind"] == "given")))
