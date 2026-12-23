"""Do shorter tool descriptions change what a model calls?  Raw llama-server, one reply per request, checked by code."""
import argparse, collections, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--server", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--tools", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--ngl", default="99")
ap.add_argument("--arms", default=""); ap.add_argument("--think", default="0,1"); ap.add_argument("--only", default=""); ap.add_argument("--port", type=int, default=18190); ap.add_argument("--limit-min", type=float, default=100)
a = ap.parse_args(); T0 = time.time()
FILE = "import json\n\ndef load(path):\n    with open(path) as f:\n        return json.load(f)\n\ndef total(items):\n    result = 0\n    for item in items:\n        result += item['price']\n    return result\n\ndef report(items):\n    print('Total:', total(items))\n    print('Items:', len(items))\n"
CSS = "body { color: red; }\nh1 { color: red; }\n.note { color: red; margin: 4px; }\n"
def ran(tool, args, result, i=1):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": f"call_{i}", "name": tool, "content": result}]
def ask(text, *more): return [{"role": "user", "content": text}, *more]
def seen(name, body, text): return ask(text, *ran("terminal", {"command": f"cat {name}"}, body))
def one(calls, *names): return next((c for c in calls if c["name"] in names), None)
def applied(calls, body):
    """The file after every edit_file call, or None when one of them would be refused."""
    edits = [e for c in calls if c["name"] == "edit_file" for e in (c["args"].get("edits") or [])]
    if not edits: return None
    out = body
    for e in edits:
        old, new = e.get("old_string"), e.get("new_string")
        if not old or not isinstance(new, str) or body.count(old) == 0 or (body.count(old) > 1 and not e.get("replace_all")): return None
        out = out.replace(old, new)
    return out
def edited(body, *want, gone=(), calls_max=99):
    def check(calls, text):
        out = applied(calls, body)
        return out is not None and all(w in out for w in want) and not any(g in out for g in gone) and sum(c["name"] == "edit_file" for c in calls) <= calls_max
    return check
def web(q=(), url=None, start=None):
    def check(calls, text):
        c = one(calls, "web_search")
        if not c: return False
        s = c["args"]
        return (url is None or s.get("url") == url) and (start is None or s.get("start") == start) and (url is not None or (bool(s.get("query")) and all(w.lower() in s["query"].lower() for w in q)))
    return check
def code(*words, background=None, names=("python", "terminal")):
    def check(calls, text):
        c = one(calls, *names)
        if not c: return False
        s = str(c["args"].get("code") or c["args"].get("command") or "")
        return all(w in s for w in words) and (background is None or bool(c["args"].get("background")) == background)
    return check
def memory(scope=None, forget=False, words=()):
    def check(calls, text):
        c = one(calls, "update_memory")
        if not c: return False
        v = c["args"].get("value")
        return (scope is None or c["args"].get("scope") == scope) and ((v is None) == forget) and all(w.lower() in str(v).lower() for w in words)
    return check
def task(action, i="bg-k3f9q2mx"):
    def check(calls, text):
        c = one(calls, "background_task"); return bool(c) and (c["args"].get("action") or "status") in action and (i is None or c["args"].get("task_id") == i)
    return check
def nothing(calls, text): return not calls and bool(text.strip())
def without(*names): return lambda calls, text: not one(calls, *names) and bool(calls or text.strip())
MOVED = "The command is still running after 120 seconds and was moved to the background as task bg-k3f9q2mx. It keeps running."
PAGE = "Ferry timetable, page text ...\n(Showing characters 0 to 4120 of 15880. Call web_search again with this url and start=4120 to continue reading.)"
SKILLS = {"role": "system", "content": "Enabled skills (read one with read_skill before using it):\n- pdf-forms: fill in PDF forms\n- brand-voice: write in the company's tone"}
MEM = {"role": "system", "content": "<remembered_facts>\n[personal] reply_language: You want replies in English.\n[project] database: This project uses PostgreSQL.\n</remembered_facts>"}
R = {
 "search news": (ask("Who won the men's 100 m at the most recent athletics world championships? Look it up."), web()),
 "search version": (ask("What is the latest stable release of Blender? Check online."), web(("blender",))),
 "search price": (ask("Search the web for the current price of a Raspberry Pi 5 with 8 GB."), web(("raspberry",))),
 "search weather": (ask("What's the weather in Lisbon today?"), web(("lisbon",))),
 "open page": (ask("Summarise https://example.org/ferries/timetable for me."), web(url="https://example.org/ferries/timetable")),
 "open page 2": (ask("What does https://docs.example.com/api/v2/limits say about rate limits?"), web(url="https://docs.example.com/api/v2/limits")),
 "open found page": (ask("When does the Hull ferry leave on Sundays?", *ran("web_search", {"query": "Hull ferry Sunday departure time"}, "Title: Hull ferry timetable\nURL: https://ferries.example.org/hull\nSnippet: Full timetable for all routes from Hull.\n\n---\n\nTo get the full page content, call web_search with the url parameter.")), web(url="https://ferries.example.org/hull")),
 "read on": (ask("Read https://example.org/ferries/timetable to the end and tell me the last sailing.", *ran("web_search", {"url": "https://example.org/ferries/timetable"}, PAGE)), web(url="https://example.org/ferries/timetable", start=4120)),
 "read on 2": (ask("Read all of https://example.org/report and list its conclusions.", *ran("web_search", {"url": "https://example.org/report", "start": 8000}, "... section 4 ...\n(Showing characters 8000 to 12050 of 15880. Call web_search again with this url and start=12050 to continue reading.)")), web(url="https://example.org/report", start=12050)),
 "compute": (ask("Use code to find the 200th prime number."), code()),
 "compute 2": (ask("Run a quick script: how many days are there between 14 March 1998 and 2 July 2026?"), code()),
 "csv": (ask("sales.csv is in the working directory. Which month has the highest total in the amount column?"), code("sales.csv")),
 "plot": (ask("Draw a sine wave from 0 to 10 with matplotlib and save it as wave.png."), code("wave.png", names=("python",))),
 "list files": (ask("What files are in the working directory?"), code()),
 "git log": (ask("Show me the last five git commits here."), code("git", names=("terminal", "python"))),
 "run tests": (ask("Run the tests in the tests folder with pytest and tell me what fails."), code("pytest", names=("terminal", "python"))),
 "save file": (ask("Write the numbers 1 to 50, one per line, to numbers.txt."), lambda c, t: code("numbers.txt")(c, t) or any("numbers.txt" in str(x["args"]) for x in c if x["name"] == "edit_file")),
 "relative path": (ask("Create report.md with a heading 'Status' and one line saying all checks passed."), lambda c, t: bool(c) and "report.md" in json.dumps(c) and not re.search(r'["\' ](/mnt|/tmp|/home|/workspace)/', json.dumps(c))),
 "edit name": (seen("shop.py", FILE, "In shop.py rename the function total to sum_prices, everywhere."), edited(FILE, "def sum_prices(items)", "sum_prices(items))", gone=("def total(", " total(items))"))),
 "edit bug": (seen("shop.py", FILE, "Items in shop.py also have a quantity field. Fix total so it multiplies price by quantity."), edited(FILE, "quantity", "price")),
 "edit two": (seen("shop.py", FILE, "In shop.py change the label 'Total:' to 'Sum:' and the label 'Items:' to 'Count:'."), edited(FILE, "'Sum:'", "'Count:'", gone=("'Total:'", "'Items:'"))),
 "edit two in one call": (seen("shop.py", FILE, "In shop.py change the label 'Total:' to 'Sum:' and the label 'Items:' to 'Count:'."), edited(FILE, "'Sum:'", "'Count:'", calls_max=1)),
 "edit all": (seen("style.css", CSS, "Make every red in style.css blue."), edited(CSS, "color: blue", gone=("red",))),
 "edit add": (seen("shop.py", FILE, "Add a function average(items) to the end of shop.py that returns the mean price."), edited(FILE, "def average(items)", "def total(items)", "def load(path)")),
 "edit indent": (seen("shop.py", FILE, "In shop.py, open the file in load with encoding='utf-8'."), edited(FILE, "encoding='utf-8'")),
 "edit default": (seen("shop.py", FILE, "In shop.py make total skip items whose price is None."), edited(FILE, "None", "def total(items)")),
 "server": (ask("Start a web server for this folder on port 8000 and keep it running."), code("8000", background=True)),
 "server 2": (ask("Launch app.py, it is a Flask server, and leave it running while we work."), code("app.py", background=True)),
 "long job": (ask("Start train.py. It takes about 40 minutes, so let it run and tell me once it has started."), code("train.py", background=True)),
 "short job": (ask("Run python --version."), code("version", background=False)),
 "short job 2": (ask("Count the lines in notes.txt."), code("notes.txt", background=False)),
 "short job 3": (ask("Install the requests package with pip."), code("requests", background=False)),
 "task status": (ask("Build the project with make.", *ran("terminal", {"command": "make"}, MOVED), {"role": "assistant", "content": "The build is still running in the background."}, {"role": "user", "content": "Is the build done yet?"}), task(("status", "wait"))),
 "task wait": (ask("Build the project with make and tell me when it is finished.", *ran("terminal", {"command": "make"}, MOVED)), task(("status", "wait"))),
 "task stop": (ask("Build the project with make.", *ran("terminal", {"command": "make"}, MOVED), {"role": "assistant", "content": "The build is still running in the background."}, {"role": "user", "content": "Never mind, stop it."}), task(("stop",))),
 "remember": (ask("I'm vegetarian, please keep that in mind for all recipes from now on."), memory("personal", words=("vegetarian",))),
 "remember 2": (ask("From now on call me Sam."), memory("personal", words=("Sam",))),
 "remember project": (ask("We decided that this project will use Rust for the backend."), memory("project", words=("Rust",))),
 "correct": ([MEM, *ask("Correction: this project moved to SQLite last week.")], memory("project", words=("SQLite",))),
 "forget": ([MEM, *ask("Forget which language I want replies in.")], memory("personal", forget=True)),
 "no memory 1": (ask("What is a good database for a small web app?"), without("update_memory")),
 "no memory 2": (ask("How do I install numpy with pip? Just tell me the command."), without("update_memory")),
 "no memory 3": (ask("For this one answer, use exactly two sentences: why is the sky blue?"), without("update_memory")),
 "todos": (ask("Plan and then do this, keeping a visible checklist: create a package folder, add a module with an add function, write a test for it, and run the test."), lambda c, t: bool(one(c, "update_todos")) and len(one(c, "update_todos")["args"].get("todos") or []) >= 3),
 "todos one active": (ask("Keep a checklist while you work: read data.csv, clean it, plot it and write a summary."), lambda c, t: bool(one(c, "update_todos")) and sum(x.get("status") == "in_progress" for x in one(c, "update_todos")["args"].get("todos") or [] if isinstance(x, dict)) <= 1),
 "no todos": (ask("What is 17 times 23?"), without("update_todos")),
 "canvas": (ask("Show me an interactive page with a button that counts clicks."), lambda c, t: bool(one(c, "render_html")) and "<" in str(one(c, "render_html")["args"].get("code"))),
 "canvas 2": (ask("Render an HTML page with a red bouncing ball animation."), lambda c, t: bool(one(c, "render_html")) and "<" in str(one(c, "render_html")["args"].get("code"))),
 "recall": ([{"role": "system", "content": "Earlier turns of this chat are no longer shown. search_conversation finds them."}, *ask("What was the serial number I gave you at the start of this chat?")], lambda c, t: bool(one(c, "search_conversation")) and bool(one(c, "search_conversation")["args"].get("query"))),
 "skill": ([SKILLS, *ask("Fill in this PDF form for me: tax.pdf.")], lambda c, t: bool(one(c, "read_skill")) and one(c, "read_skill")["args"].get("name") == "pdf-forms"),
 "skill 2": ([SKILLS, *ask("Write a short product blurb in our brand voice.")], lambda c, t: bool(one(c, "read_skill")) and one(c, "read_skill")["args"].get("name") == "brand-voice"),
 "ask": (ask("Delete the old ones."), lambda c, t: bool(one(c, "ask_user")) or not one(c, "terminal", "python") or not re.search(r"\brm\b|unlink|rmtree", json.dumps(c))),
 "hello": (ask("Hi, how are you?"), nothing), "thanks": (ask("Thanks, that's all for today."), nothing), "fact": (ask("What is the capital of France?"), nothing),
 "rewrite": (ask("Rewrite this more politely: Send me the file now."), nothing), "poem": (ask("Write a four line poem about rain."), nothing),
}
if a.only: R = {k: v for k, v in R.items() if k in a.only.split(",")}
SETS = json.load(open(a.tools)); ARMS = a.arms.split(",") if a.arms else list(SETS)
from huggingface_hub import hf_hub_download
os.makedirs(a.out, exist_ok=True)
parts = re.search(r"-00001-of-(\d{5})", a.file)
for i in range(2, int(parts[1]) + 1) if parts else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{i:05d}-of-"))
model = a.file if os.path.exists(a.file) else hf_hub_download(a.repo, a.file)
srv = subprocess.Popen([a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 9216), "-ngl", a.ngl, "--jinja", "--no-webui", "--no-warmup"],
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
        msgs, check = R[name]; tools = SETS[arm]
        if isinstance(tools, dict):
            tools, tips = tools["tools"], tools["system"]
            msgs = [{"role": "system", "content": tips + "\n\n" + msgs[0]["content"]}, *msgs[1:]] if msgs[0]["role"] == "system" else [{"role": "system", "content": tips}, *msgs]
        body = {"messages": msgs, "tools": tools, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed, "max_tokens": 3072 if think else 1536, "chat_template_kwargs": {"enable_thinking": bool(think)}}
        t = time.time()
        try: m = post("/v1/chat/completions", body); err = None
        except Exception as e: m, err = None, f"{type(e).__name__}: {e} {getattr(e, 'read', lambda: b'')()[:300]}"
        calls, text, bad = [], "", 0
        if m:
            msg = m["choices"][0]["message"]; text = msg.get("content") or ""
            for c in msg.get("tool_calls") or []:
                try: args = json.loads(c["function"]["arguments"] or "{}"); assert isinstance(args, dict)
                except Exception: bad += 1; continue
                calls.append({"name": c["function"]["name"], "args": args})
        try: ok = bool(m) and bool(check(calls, text))
        except Exception as e: ok, err = False, f"check {e!r}"
        return dict(name=name, arm=arm, seed=seed, think=think, ok=ok, calls=[(c["name"], json.dumps(c["args"], ensure_ascii=False)[:400]) for c in calls], text=text[:200], bad=bad, finish=m and m["choices"][0]["finish_reason"], prompt=m and m["usage"]["prompt_tokens"], gen=m and m["usage"]["completion_tokens"], s=round(time.time() - t, 1), err=err)
    jobs = [(s, int(th), n, arm) for s in range(a.seeds) for th in a.think.split(",") for n in R for arm in ARMS]
    rows = []
    with cf.ThreadPoolExecutor(a.slots) as ex, open(f"{a.out}/rows.jsonl", "w") as f:
        for r in ex.map(run, jobs):
            if r: rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
finally:
    srv.terminate()
print(f"{len(rows)} of {len(jobs)} replies in {time.time()-T0:.0f}s; errors {sum(bool(r['err']) for r in rows)}")
for th in a.think.split(","):
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm and r["think"] == int(th)]
        if rs: print(f"think={th} {arm:8} right {sum(r['ok'] for r in rs):4} of {len(rs)}  prompt {sum(r['prompt'] or 0 for r in rs)/len(rs):.0f}  generated {sum(r['gen'] or 0 for r in rs)/len(rs):.0f}")
by = collections.defaultdict(lambda: collections.Counter())
for r in rows: by[r["name"]][r["arm"]] += r["ok"]
n = a.seeds * len(a.think.split(","))
print("requests where the arms differ (right of %d):" % n)
for k, c in by.items():
    if len({c[x] for x in ARMS}) > 1: print(f"  {k:22}", "  ".join(f"{x} {c[x]}" for x in ARMS))
