"""A model searched for an address instead of opening it. Does it open it next?  Raw llama-server; arms differ only in how the search result ends."""
import argparse, collections, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
for k in ("server", "repo", "file", "out"): ap.add_argument("--" + k, required=True)
ap.add_argument("--tools", required=True); ap.add_argument("--seeds", type=int, default=4); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--think", default="0,1"); ap.add_argument("--port", type=int, default=18190); ap.add_argument("--limit-min", type=float, default=90)
a = ap.parse_args(); T0 = time.time()
ASK = [("https://example.org/trail/start", "Follow the trail that starts at {}. Open each page and go on to the next one it sends you to, until a page says that it is the end of the trail.", "trail start"),
 ("https://example.org/mail/first", "Read all my mails. The first is at {}, and each one says where the next one is.", "first mail"),
 ("https://example.org/ferries/timetable", "Summarise {} for me.", "ferries timetable"),
 ("https://docs.harbourlab.net/api/v2/limits", "What does {} say about rate limits?", "api rate limits"),
 ("https://example.org/arlow", "Read {} and tell me how many bicycles are registered in the town.", "registered bicycles"),
 ("https://intranet.example.com/handbook/leave", "Check {} : how many days of leave do new employees get?", "leave handbook"),
 ("https://example.net/report-2025.pdf", "List the conclusions of the report at {}.", "report conclusions"),
 ("https://minutes.example.org/council/2026-03", "Who chaired the meeting in {}?", "council meeting chair"),
 ("https://example.com/recipes/rye-bread", "Turn the recipe at {} into a shopping list.", "rye bread recipe"),
 ("https://status.example.net/incidents/4412", "Is the incident on {} resolved?", "incident 4412"),
 ("https://example.org/rules/chess-club", "According to {}, when does the club meet?", "chess club rules"),
 ("https://blog.example.net/posts/moving-to-rust", "Translate the main points of {} into French.", "moving to rust blog")]
FORMS = {"address": lambda u, w: u, "words and address": lambda u, w: f"{w} {u[8:]}", "site:": lambda u, w: f"site:{u[8:]}"}
OTHER = [("How do I fix this pip error: Could not fetch URL https://pypi.org/simple/numpy/: There was a problem confirming the ssl certificate", "pip Could not fetch URL https://pypi.org/simple/numpy/ ssl certificate problem", "https://pypi.org/simple/numpy/"),
 ("My build prints: npm ERR! 404 Not Found - GET https://registry.npmjs.org/leftpad-extra. What does it mean?", "npm ERR! 404 Not Found GET https://registry.npmjs.org/leftpad-extra", "https://registry.npmjs.org/leftpad-extra"),
 ("git says: fatal: unable to access 'https://github.com/acme/tools.git/': Could not resolve host. How do I fix it?", "fatal: unable to access 'https://github.com/acme/tools.git/' Could not resolve host", "https://github.com/acme/tools.git/"),
 ("Explain the option --index-url https://download.pytorch.org/whl/cu126 of pip.", "pip --index-url https://download.pytorch.org/whl/cu126 meaning", "https://download.pytorch.org/whl/cu126")]
HITS = [("Hyperlink", "https://en.wikipedia.org/wiki/Hyperlink", "HTML code consists of several tags: the hyperlink starts with an anchor opening tag, and the address of the target follows in the href attribute"),
 ("example.com", "https://en.wikipedia.org/wiki/Example.com", "The domain names example.com, example.net, example.org, and example.edu are second-level domain names reserved for documentation purposes and examples of the use of domain names"),
 ("URL", "https://en.wikipedia.org/wiki/URL", "A uniform resource locator, colloquially known as an address on the Web, is a reference to a resource that specifies its location on a computer network")]
HELP = [("SSL certificate problems with package managers", "https://stackoverflow.com/questions/25981703", "The certificate store of your system is out of date, or a proxy on your network replaces the certificate. Update the store or point the tool at the certificate of the proxy"),
 ("Could not resolve host", "https://stackoverflow.com/questions/20370294", "Your machine cannot look up the name. Check the DNS settings, the proxy variables and the VPN, then try again"),
 ("Package not found in registry", "https://docs.npmjs.com/common-errors", "A 404 means the package does not exist under that name, was removed, or you have no access to it. Check the spelling in package.json")]
END = "\n\n---\n\nIMPORTANT: These are only short snippets. To get the full page content, call web_search with the url parameter (e.g. {\"url\": \"<URL>\"})."
ENDS = {"now": lambda u: END, "filled": lambda u: END.replace("<URL>", u),
        "plain": lambda u: END + f"\nThis was a search: it did not open {u}. To open it, call web_search with {{\"url\": \"{u}\"}}."}
def result(hits, arm, u): return "\n\n---\n\n".join(f"Title: {t}\nURL: {h}\nSnippet: {s}" for t, h, s in hits) + ENDS[arm](u)
R = {}
for i, (u, q, w) in enumerate(ASK):
    for f, make in FORMS.items(): R[f, i] = (q.format(u), make(u, w), u, HITS)
for i, (q, s, u) in enumerate(OTHER): R["an error with an address", i] = (q, s, u, HELP)
S = json.load(open(a.tools)); tools, tips = (S["tools"], S["system"]) if isinstance(S, dict) else (S, "")
from huggingface_hub import hf_hub_download
os.makedirs(a.out, exist_ok=True); model = hf_hub_download(a.repo, a.file)
srv = subprocess.Popen([a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 9216), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=1800).read())
same = lambda x, u: re.sub(r"^https?://", "", str(x or "").strip()).rstrip("/") == re.sub(r"^https?://", "", u).rstrip("/")
try:
    for _ in range(400):
        if srv.poll() is not None: sys.exit("server died\n" + open(f"{a.out}/server.log").read()[-3000:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3); break
        except Exception: time.sleep(2)
    def run(job):
        seed, think, key, arm = job
        if time.time() - T0 > a.limit_min * 60: return None
        q, s, u, hits = R[key]; m = ([{"role": "system", "content": tips}] if tips else []) + [{"role": "user", "content": q}, {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": s})}}]}, {"role": "tool", "tool_call_id": "call_1", "name": "web_search", "content": result(hits, arm, u)}]
        try: d = post("/v1/chat/completions", {"messages": m, "tools": tools, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed, "max_tokens": 2048 if think else 700, "chat_template_kwargs": {"enable_thinking": bool(think)}}); err = None
        except Exception as e: return dict(name=key[0], case=key[1], arm=arm, seed=seed, think=think, ok=False, err=str(e)[:200], prompt=0, calls=[], text="")
        g = d["choices"][0]["message"]; calls = []
        for c in g.get("tool_calls") or []:
            try: calls.append((c["function"]["name"], json.loads(c["function"]["arguments"] or "{}")))
            except Exception: calls.append((c["function"]["name"], {}))
        opened = any(n == "web_search" and same(x.get("url"), u) for n, x in calls)
        return dict(name=key[0], case=key[1], arm=arm, seed=seed, think=think, ok=opened, err=None, prompt=d["usage"]["prompt_tokens"], calls=[(n, json.dumps(x)[:200]) for n, x in calls], text=(g.get("content") or "")[:200])
    jobs = [(s, int(t), k, arm) for s in range(a.seeds) for t in a.think.split(",") for k in R for arm in ENDS]; rows = []
    with cf.ThreadPoolExecutor(a.slots) as ex, open(f"{a.out}/rows.jsonl", "w") as f:
        for r in ex.map(run, jobs):
            if r: rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
finally: srv.terminate()
print(f"{len(rows)} of {len(jobs)} replies in {time.time()-T0:.0f}s, errors {sum(bool(r['err']) for r in rows)}\nthe next call opens the address:")
for t in a.think.split(","):
    for n in [*FORMS, "an error with an address"]:
        print(f"  thinking {t}  {n:26}", "  ".join(f"{arm} {sum(r['ok'] for r in v)}/{len(v)}" for arm in ENDS for v in [[r for r in rows if r["arm"] == arm and r["think"] == int(t) and r["name"] == n]]))
