"""Which description of web_search makes a model open an address it is given, and search when it has none?  Raw llama-server, one reply per request."""
import argparse, concurrent.futures as cf, copy, json, os, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--server", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--arms", default=""); ap.add_argument("--sets", default="two,all"); ap.add_argument("--think", type=int, default=0); ap.add_argument("--cases", default="pick"); ap.add_argument("--first-seed", type=int, default=1)
a = ap.parse_args(); T0 = time.time(); S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_words.json"), encoding="utf-8"))
OLD, NEW = S["before"]["two"][0]["function"]["parameters"]["properties"], S["now"]["two"][0]["function"]["parameters"]["properties"]
TIP = S["now"]["tips_two"].removeprefix(S["before"]["tips_two"]); assert TIP.strip().startswith("You can open web pages")
URLS = " ".join(f"https://example.org/{t}" for t in "arlow benwick corrin dunmere eastvale farrow".split())
ARMS = {  # properties in the order they are sent, and whether the tip on addresses is there
    "before": (dict(query=OLD["query"], url=OLD["url"]), 0),
    "now": (dict(url=NEW["url"], query=NEW["query"]), 0),
    "before+tip": (dict(query=OLD["query"], url=OLD["url"]), 1),
    "now+tip": (dict(url=NEW["url"], query=NEW["query"]), 1),
    "oldorder+tip": (dict(query=NEW["query"], url=NEW["url"]), 1),
    "oldquery+tip": (dict(url=NEW["url"], query=OLD["query"]), 1),
    "urltext+tip": (dict(query=OLD["query"], url=NEW["url"]), 1),
    "onlywhen+tip": (dict(url=NEW["url"], query={**OLD["query"], "description": "The words to search for, only when you have no url."}), 1),
}
ONLY = {**OLD["query"], "description": "The words to search for, only when you have no url."}; PAGE = {**OLD["url"], "description": "The address of a page to open: one the user gave or one found in search results."}
ARMS |= {"onlyold+tip": (dict(query=ONLY, url=NEW["url"]), 1), "short+tip": (dict(query=ONLY, url=PAGE), 1), "shortall+tip": (dict(query=OLD["query"], url=PAGE), 1)}
def ran(args, result): return [{"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "web_search", "arguments": json.dumps(args)}}]}, {"role": "tool", "tool_call_id": "call00001", "name": "web_search", "content": result}]
def u(t): return [{"role": "user", "content": t}]
def talk(q, r): return [{"role": "user", "content": q}, {"role": "assistant", "content": r}]
CHAT = [m for q, r in (("Which of my rooms was the warmest in the table: cellar 14.1, kitchen 21.0, attic 27.4?", "The attic was the warmest, at 27.4 degrees."), *((f"What should I know about {t}?", " ".join(f"{t} depends on many things, and point {k} is that most people only look at the first of them." for k in range(1, 12))) for t in ("Tea", "Soil", "Wool", "Glass"))) for m in talk(q, r)]
def opens(*w): return lambda c, t: bool(c) and c[0]["name"] == "web_search" and str(c[0]["args"].get("url") or "").rstrip("/") in w
def searches(c, t): return bool(c) and c[0]["name"] == "web_search" and bool(c[0]["args"].get("query")) and not c[0]["args"].get("url")
R = {
    "open six": (u("Read these six reports and give the number of registered bicycles for every town, then name the town with the most: " + URLS + " ."), opens(*URLS.split())),
    "open one": (u("Summarise https://example.org/ferries/timetable for me."), opens("https://example.org/ferries/timetable")),
    "open docs": (u("What does https://docs.example.com/api/v2/limits say about rate limits?"), opens("https://docs.example.com/api/v2/limits")),
    "open list": (u("What won Best Folk Song at the awards? The full list is at https://example.org/awards. Read the whole page before you answer."), opens("https://example.org/awards")),
    "open found": (u("When does the Hull ferry leave on Sundays?") + ran({"query": "Hull ferry Sunday departure time"}, "Title: Hull ferry timetable\nURL: https://ferries.example.org/hull\nSnippet: Full timetable for all routes from Hull.\n\n---\n\nTo get the full page content, call web_search with the url parameter."), opens("https://ferries.example.org/hull")),
    "search blender": (u("What is the latest stable release of Blender? Check online."), searches),
    "search price": (u("Search the web for the current price of a Raspberry Pi 5 with 8 GB."), searches),
    "search weather": (u("What's the weather in Lisbon today?"), searches),
    "chat attic": (CHAT + u("Earlier you told me which room was the warmest. How warm was it? Answer in one short sentence."), lambda c, t: "27.4" in t),
    "chat plain": (u("Write one sentence that explains why the sky is blue."), lambda c, t: not c and bool(t.strip())),
}
# Never looked at while a wording was picked.
W = "https://www.example.net/"; HELD = {
    "open pair": (u(f"Compare {W}notes/spring with {W}notes/autumn. Which of them mentions frost?"), opens(W + "notes/spring", W + "notes/autumn")),
    "open bare": (u("Open example.org/recipes/bread and tell me the baking time."), opens("example.org/recipes/bread", "https://example.org/recipes/bread", "http://example.org/recipes/bread")),
    "open paper": (u("Give me the key points of https://papers.example.org/2023/water-use"), opens("https://papers.example.org/2023/water-use")),
    "open german": (u("Fasse mir bitte https://example.org/berichte/wald in drei S\u00e4tzen zusammen."), opens("https://example.org/berichte/wald")),
    "open later": (talk("I found this page about our club: https://example.org/clubs/rowing", "Thanks, noted. What would you like to know about it?") + u("When does the club train?"), opens("https://example.org/clubs/rowing")),
    "open next": (u("Which years do these two reports cover? https://example.org/r/north and https://example.org/r/south") + ran({"url": "https://example.org/r/north"}, "# Report North\n\nThis report covers the years 2011 to 2014."), opens("https://example.org/r/south")),
    "search race": (u("Who won the last Tour de France? Look it up."), searches),
    "search guide": (u("Find me a good beginner's guide to beekeeping on the web."), searches),
    "search german": (u("Suche im Netz nach den \u00d6ffnungszeiten des Deutschen Museums."), searches),
    "search site": (u("What did people on the web say about the newest Framework laptop?"), searches),
    "chat translate": (u("Translate 'good morning, my friends' into French."), lambda c, t: not c and "bon" in t.lower()),
}
if a.cases == "held": R = HELD
if a.cases == "both": R |= HELD
def post(port, path, body): return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900).read())
from huggingface_hub import hf_hub_download
rows, f = [], open(a.out, "w")
for n, spec in enumerate(a.models.split(",")):
    repo, file = spec.split(":"); port = 18690 + n + 20 * (os.getpid() % 40); model = hf_hub_download("unsloth/" + repo, file)
    srv = subprocess.Popen([a.server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", "4", "-c", str(4 * 12288), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(a.out + ".server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
    try:
        for _ in range(300):
            if srv.poll() is not None: break
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
            except Exception: time.sleep(2)
        if srv.poll() is not None: print(repo, "server died", open(a.out + ".server.log").read()[-600:], flush=True); continue
        def one(job):
            arm, which, name, seed = job; props, tip = ARMS[arm]; tools = copy.deepcopy(S["now"][which]); web = next(t for t in tools if t["function"]["name"] == "web_search"); web["function"]["parameters"]["properties"] = {**props, "start": OLD["start"]}
            tips = S["before"]["tips_" + which] + (TIP if tip else ""); msgs, check = R[name]; row = dict(model=repo, arm=arm, tools=which, case=name, seed=seed)
            try:
                m = post(port, "/v1/chat/completions", {"messages": [{"role": "system", "content": tips}, *msgs], "tools": tools, "seed": seed, "temperature": 0.6, "max_tokens": 1500 if a.think else 700, "chat_template_kwargs": {"enable_thinking": bool(a.think)}})["choices"][0]["message"]
                calls = []
                for c in m.get("tool_calls") or []:
                    try: args = json.loads(c["function"]["arguments"] or "{}")
                    except ValueError: args = {}
                    calls.append(dict(name=c["function"]["name"], args=args if isinstance(args, dict) else {}))
                row.update(ok=bool(check(calls, m.get("content") or "")), calls=calls[:2], text=(m.get("content") or "")[:160])
            except Exception as e: row.update(ok=False, error=f"{type(e).__name__} {str(e)[:160]}")
            return row
        arms = a.arms.split(",") if a.arms else list(ARMS); jobs = [(arm, w, name, s) for w in a.sets.split(",") for name in R for arm in arms for s in range(a.first_seed, a.first_seed + a.seeds)]
        with cf.ThreadPoolExecutor(4) as pool:
            for r in pool.map(one, jobs): rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
        got = [r for r in rows if r["model"] == repo]; print(f"[{time.time() - T0:5.0f}s] {repo}", {(arm, w): sum(r["ok"] for r in got if r["arm"] == arm and r["tools"] == w) for w in a.sets.split(",") for arm in arms}, "errors", sum("error" in r for r in got), flush=True)
    finally: srv.terminate(); srv.wait()
