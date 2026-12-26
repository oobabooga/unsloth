"""One model, three sampling arms, the same prompts side by side in one llama-server. Writes rows.jsonl as it goes."""
import argparse, concurrent.futures as cf, glob, json, os, random, re, subprocess, sys, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from loopdef import loop, foreign, tail_repeat, distinct_share
from funcs import F
ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--server", required=True); ap.add_argument("--out", default="out")
ap.add_argument("--arms", default="A,B,C"); ap.add_argument("--part", type=int, default=0); ap.add_argument("--parts", type=int, default=1); ap.add_argument("--units", type=int, default=36); ap.add_argument("--start", type=int, default=0)
ap.add_argument("--slots", type=int, default=8); ap.add_argument("--ctx", type=int, default=16384); ap.add_argument("--launch-min", type=float, default=65); ap.add_argument("--stop-min", type=float, default=95)
ap.add_argument("--port", type=int, default=18391); ap.add_argument("--ngl", default="99")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time(); mins = lambda: (time.time() - T0) / 60
ARMS = {"A": dict(temperature=0.6, presence_penalty=1.5, min_p=0.0), "B": dict(temperature=1.0, presence_penalty=0.0, min_p=0.0), "C": dict(temperature=1.0, presence_penalty=1.5, min_p=0.01),
        "M": dict(temperature=1.0, presence_penalty=1.5, min_p=0.0)}
P = json.load(open(os.path.join(HERE, "problems.json"))); aime = [x for x in P if x["id"].startswith("aime")]; other = [x for x in P if not x["id"].startswith("aime")]
random.Random(5).shuffle(aime); random.Random(6).shuffle(other)
norm = lambda s: re.sub(r"\\(?:left|right|!|,|;|text|mathrm|displaystyle)|\\[dt]?frac|[\s{}$,]|\.$", "", str(s).replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")).strip()
def boxed(t):
    k = t.rfind("\\boxed{")
    if k < 0: return None
    d, i = 1, k + 7
    while i < len(t) and d: d += {"{": 1, "}": -1}.get(t[i], 0); i += 1
    return t[k + 7:i - 1]
def math_ok(want): return lambda t: boxed(t) is not None and norm(boxed(t)) == norm(want)
BOX = "\n\nPut the final answer in \\boxed{}."
def file_unit(k):
    fs = random.Random(100 + k).sample(F, 14)
    ask = "Write one complete Python file, tools.py, with these 14 functions. Every function needs a docstring with an example and full type hints, and the file ends with a function self_test() that checks every function with three asserts or more. Use the standard library only. Give the whole file in one code block.\n\n" + "\n".join(f"{i + 1}. {n}: {d}." for i, (n, d, _) in enumerate(fs))
    def check(t):
        b = re.findall(r"```(?:python|py)?\n(.*?)```", t, re.S); code = max(b, key=len) if b else ""
        if not code: return dict(right=False, functions=0, of=14)
        good = 0
        for n, _, c in fs:
            try: good += subprocess.run([sys.executable, "-I", "-c", code.split("if __name__")[0] + f"\nimport sys\nsys.exit(0 if ({c}) else 1)\n"], capture_output=True, timeout=20, cwd=a.out).returncode == 0
            except subprocess.TimeoutExpired: pass
        return dict(right=good >= 13, functions=good, of=14)
    return [(ask, check)]
TEXTS = ["Write the full rule book of a board game you invent, 'The Salt Road', for 2 to 5 players: story, parts list, set-up, all phases of a turn, trade, storms, caravans, end of the game, scoring with a worked example, 30 event cards with name and effect, and a page of questions and answers. At least 3,000 words.",
 "Write a single HTML file for the web shop of a bicycle repair workshop: header with navigation, opening hours, a price table with 40 different repairs (each with its own text and price), a booking form with checks in plain JavaScript, 12 questions and answers that open on a click, a gallery drawn with inline SVG, and a footer. All CSS inline in one style block. Give the whole file.",
 "Write a short story of at least 3,000 words about a lighthouse keeper who finds that the lamp shows ships which will only pass next year. Give it seven chapters with titles, dialogue in every chapter, and an ending that explains the first sentence.",
 "Write a reference manual for an imaginary command line program, 'tide', that manages backups: overview, install, 25 commands each with its own synopsis, options, two examples and exit codes, the configuration file with all keys, troubleshooting with 15 cases, and a glossary. At least 3,000 words.",
 "Write a detailed 12-week plan for someone who wants to run a first marathon in under four hours: for every week a table with seven days (distance, pace, purpose), a paragraph on what changes and why, food, sleep, warning signs, and at the end the plan for the race day hour by hour.",
 "Write a TypeScript file that implements a spreadsheet engine without libraries: cell references, ranges, the functions SUM, AVERAGE, MIN, MAX, IF, COUNT, ROUND, CONCAT, a tokenizer, a parser, a dependency graph with detection of cycles, recalculation in the right order, undo and redo, CSV import and export, and 25 unit tests at the end. Give the whole file."]
PLANTED = [("My name is Ilse, my workshop is in Tarvik and I have 4,730 euros for it.", "how a small workshop should choose its first ten machines", "What is my name, where is my workshop, and how many euros are left if I buy one machine for 1,280 euros and two for 415 euros each?", ["ilse", "tarvik", "2620"]),
 ("I teach 27 pupils in class 8c, and our trip to Brenholt starts on 14 May.", "how to plan a week of lessons about rivers", "Which class do I teach, where do we go, and what do 27 tickets at 18 euros and 3 adult tickets at 26 euros cost together?", ["8c", "brenholt", "564"]),
 ("My boat is called Morna, it is 11 metres long and lies in berth 58.", "how to get a sailing boat ready for the winter", "What is my boat called, in which berth does it lie, and what do I pay for 7 months at 23 euros a metre and month?", ["morna", "58", "1771"]),
 ("Our choir has 34 singers, we meet in Halden Hall and the concert is on 6 December.", "how to teach a choir a hard piece in eight rehearsals", "Where do we meet, on which day is the concert, and how many scores do I need if every pair of singers shares one and I want 5 spare ones?", ["halden", "6 december|december 6", "22"]),
 ("I run a bakery called Kornblum with 6 ovens, and each oven bakes 48 loaves an hour.", "how sourdough works, step by step, with the usual faults and what causes them", "What is my bakery called, how many ovens do I have, and how many loaves do all of them bake in three and a half hours?", ["kornblum", "6|six", "1008"]),
 ("My server is called pelican, has 96 GB of memory and stands in rack 12.", "how to find a memory leak in a service that runs for weeks", "What is my server called, in which rack does it stand, and how many processes of 3.5 GB fit into three quarters of its memory?", ["pelican", "12", "20"])]
def chat_unit(k):
    fact, topic, last, want = PLANTED[k % 6]; x, y = other[2 * k], other[2 * k + 1]
    def facts(t): u = t.lower().replace(",", "").replace("\u202f", "").replace("*", ""); return all(re.search(rf"(?<![0-9])(?:{w})(?![0-9])", u) for w in want)
    return [(f"{fact} Please explain in depth {topic}. Use headings and at least 1,200 words.", None), ("Now something else. " + x["q"] + BOX, math_ok(x["a"])), (y["q"] + BOX, math_ok(y["a"])), (last, facts)]
def unit(i):
    """Of every six: three hard questions, one file with checks, one long text, one chat of four turns."""
    r, k = i % 6, i // 6
    if r in (0, 2, 4): q = aime[(3 * k + r // 2) % 30]; return "math", q["id"], [(q["q"] + BOX, math_ok(q["a"]))]
    if r == 1: return "file", f"file{k}", file_unit(k)
    if r == 3: return "text", f"text{k % 6}", [(TEXTS[k % 6], None)]
    return "chat", f"chat{k}", chat_unit(k)
if __name__ == "__main__":
    log = lambda *x: print(f"[{mins():.1f}]", *x, flush=True)
    from huggingface_hub import hf_hub_download
    model = hf_hub_download(a.repo, a.file); log("model there")
    cmd = [a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * a.ctx), "-ngl", a.ngl, "--jinja", "--no-warmup"]
    srv = subprocess.Popen(cmd, stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=":".join([os.path.dirname(a.server), os.environ.get("LD_LIBRARY_PATH", "")])))
    url = f"http://127.0.0.1:{a.port}"
    for _ in range(600):
        if srv.poll() is not None: print(open(f"{a.out}/server.log").read()[-3000:]); sys.exit("server died")
        try: urllib.request.urlopen(url + "/health", timeout=3); break
        except Exception: time.sleep(1)
    props = json.load(urllib.request.urlopen(url + "/props")); log("SERVER up, slot window", (props.get("default_generation_settings") or {}).get("n_ctx"), props.get("build_info")); T0 = time.time()
    lock = threading.Lock(); rows = open(f"{a.out}/rows.jsonl", "a")
    def reply(msgs, arm):
        body = dict(model="m", messages=msgs, stream=True, stream_options={"include_usage": True}, cache_prompt=True, top_p=0.95, top_k=20, repeat_penalty=1.0, chat_template_kwargs={"enable_thinking": True}, **ARMS[arm])
        r = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}); th, an, fin, use, tim, t = [], [], None, {}, {}, time.time()
        with urllib.request.urlopen(r, timeout=1800) as s:
            for line in s:
                if not line.startswith(b"data: {"): continue
                d = json.loads(line[6:]); use = d.get("usage") or use; tim = d.get("timings") or tim
                for c in d.get("choices") or []:
                    x = c.get("delta") or {}; th.append(x.get("reasoning_content") or ""); an.append(x.get("content") or ""); fin = c.get("finish_reason") or fin
                if mins() > a.stop_min: fin = "stopped by the test"; break
        return "".join(th), "".join(an), fin, use.get("completion_tokens") or tim.get("predicted_n"), round(time.time() - t, 1), use.get("prompt_tokens")
    def run(i, arm):
        kind, name, turns = unit(i); msgs = []
        for k, (ask, check) in enumerate(turns):
            msgs.append({"role": "user", "content": ask}); row = dict(model=a.file, unit=i, kind=kind, name=name, turn=k, arm=arm)
            try:
                th, an, fin, n, sec, pn = reply(msgs, arm); whole = th + "\n" + an; res = check(an) if check else None
                row.update(finish=fin, tokens=n, seconds=sec, prompt=pn, loop=loop(whole, fin), block=tail_repeat(whole), distinct=round(distinct_share(whole), 3), foreign=foreign(an)[:5], right=res if not isinstance(res, dict) else res["right"], detail=res if isinstance(res, dict) else None, thought_chars=len(th), answer_chars=len(an), thought=th, answer=an)
                msgs.append({"role": "assistant", "content": an, "reasoning_content": th})
            except Exception as e: row.update(error=repr(e)[:300])
            with lock: rows.write(json.dumps(row, ensure_ascii=False) + "\n"); rows.flush()
            log("ROW", i, name, k, arm, *(f"{x}={row.get(x)}" for x in ("finish", "tokens", "seconds", "loop", "right", "error")))
            if row.get("error") or row["finish"] in ("length", "stopped by the test"): break   # the window is full: the chat ends here
    arms = a.arms.split(","); todo = [i for i in range(a.start, a.units) if i % a.parts == a.part] if a.parts > 6 else [i for i in range(a.start, a.units) if (i // 6) % a.parts == a.part]
    jobs = [(i, arms[(j + i) % len(arms)]) for i in todo for j in range(len(arms))]; it = iter(jobs); started = set()
    def worker():
        while True:
            with lock:
                j = next(it, None)
                if j is None or (mins() > a.launch_min and j[0] not in started): return
                started.add(j[0])
            run(*j)
    with cf.ThreadPoolExecutor(a.slots) as ex: [f.result() for f in [ex.submit(worker) for _ in range(a.slots)]]
    log("FINISHED", len(started), "of", len(todo), "units"); srv.terminate()
