#!/usr/bin/env python3
"""Chats with a real MLX model through Studio's own /v1/chat/completions, as the chat page sends them. One side, one model, one window per run.
python mlx_chats.py --checkout TREE --side before|now --model REPO --ctx 4096 --plan lists10:1,lists10:2,... [--think] --out rows.jsonl"""
import argparse, copy, ctypes, faulthandler, json, os, random, re, statistics, subprocess, sys, tempfile, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
for x in ("--checkout", "--side", "--model", "--ctx", "--plan", "--out"): ap.add_argument(x, required=True)
ap.add_argument("--think", action="store_true"); ap.add_argument("--limit", type=float, default=240); ap.add_argument("--budget-min", type=float, default=12); ap.add_argument("--any-engine", action="store_true")
ap.add_argument("--gguf", default=""); ap.add_argument("--page", default="", help="main | new: the request as the page sends it, and its own request to go on"); a = ap.parse_args(); a.ctx = int(a.ctx); T0 = time.time(); OUT = Path(a.out).resolve(); NOW = Path(str(OUT) + ".now")
os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="home_", dir=str(OUT.parent)); B = Path(a.checkout).resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B)); sys.path.insert(1, str(HERE))
# As studio/backend/main.py does before anything loads torch (since #26950; older sides do not have it).
if sys.platform != "win32":
    try: from utils.subprocess_compat import run_without_science_packages
    except ImportError: pass
    else: run_without_science_packages()
import compact_model_eval as CM
from p0_evidence_trace import fixture
from core.inference import tools as T_
from core.inference.orchestrator import get_inference_backend
import core.inference.orchestrator as O_
import routes.inference as R
from storage import studio_db
from utils.models.model_config import ModelConfig
from utils.inference.inference_config import SAMPLING_FIELD_NAMES, resolve_effective_sampling
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
assert str(B) in O_.__file__, O_.__file__
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False; C = TestClient(app)
be = get_inference_backend(); repo = a.model; KEY = dict(side=a.side, model=repo, ctx=a.ctx, think=a.think, engine="gguf" if a.gguf else "transformers")
JAIL = ["/usr/bin/sandbox-exec", "-p", '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (subpath "/private/var/folders") (subpath "/private/tmp") (literal "/dev/null"))'] if sys.platform == "darwin" else []
def put(row):
    with open(OUT, "a", encoding="utf-8") as f: f.write(json.dumps({**KEY, **row}, ensure_ascii=False) + "\n")
there = [json.loads(x) for x in open(OUT, encoding="utf-8")] if OUT.exists() else []; there = {(r["case"], r["seed"], r.get("samp")) for r in there if all(r.get(k) == v for k, v in KEY.items()) and "case" in r}
if NOW.exists():  # the chat that hung in the run before this one
    hung = json.loads(NOW.read_text()); NOW.unlink()
    if (hung["case"], hung["seed"], hung.get("samp")) not in there: put(dict(hung, right=0, of=1, err="HANG: the chat did not end", empty=True, secs=a.limit, rounds=[])); there.add((hung["case"], hung["seed"], hung.get("samp")))

# --- the web: only the pages of the task
PAGES = {}
def download(url, **k):
    body = PAGES.get(url.rstrip("/")); return ("text", url, body) if body else "Failed to fetch URL: HTTP 404"
T_._download_page = download; T_._ddgs_text = lambda *x, **k: []

# --- every request to the model: time to the first text, tokens read and reused
ROUNDS, LIVE = [], {"depth": 0, "cancel": None, "late": False}
def ending(ms):
    """What the request ends in, when it goes on inside a reply."""
    m = (ms or [{}])[-1]; return (str(m.get("content") or "") + json.dumps(m.get("tool_calls") or ""))[-700:] if m.get("role") == "assistant" else ""
def heard(real):
    """llama.cpp: every request as it was sent, and all that came back."""
    def run(*x, **k):
        resp = x[0] if x else k.get("response"); LIVE["cancel"] = k.get("cancel_event") or (x[1] if len(x) > 1 else None); t0 = time.time(); first, got = None, []
        try: sent = json.loads(resp.request.read())
        except Exception: sent = {}
        try:
            for text in real(*x, **k): first = first or time.time() - t0; got.append(text if isinstance(text, str) else text.decode("utf-8", "replace")); yield text
        finally:
            said, tim, fin = "", {}, None
            for l in "".join(got).split("\n"):
                try: e = json.loads(l[6:]) if l.startswith("data: {") else {}
                except ValueError: e = {}
                tim = e.get("timings") or tim
                for c in e.get("choices") or []:
                    d = c.get("delta") or {}; fin = c.get("finish_reason") or fin; said += (d.get("reasoning_content") or "") + (d.get("content") or "")
                    for q in d.get("tool_calls") or []: f = q.get("function") or {}; said += (f"<<CALL {f['name']}>>" if f.get("name") else "") + (f.get("arguments") or "")
            ms = sent.get("messages") or []
            if ms or sent.get("prompt"): ROUNDS.append(dict(first=round(first, 3) if first else None, secs=round(time.time() - t0, 2), last=ms[-1].get("role") if ms else "prompt", n=len(ms), chars=len(json.dumps(ms)), read=tim.get("prompt_n"), reused=tim.get("cache_n"), read_ms=round(tim.get("prompt_ms") or 0), wrote=tim.get("predicted_n"), wrote_ms=round(tim.get("predicted_ms") or 0), finish=fin, piece=said, on=ending(ms) or str(sent.get("prompt") or "")[-700:]))
    return run
FORCE = []
def watched(real):
    def run(*x, **k):
        if LIVE["depth"]: yield from real(*x, **k); return
        LIVE["depth"] += 1; LIVE["cancel"] = k.get("cancel_event"); holder = k.get("stats_holder")
        if holder is None: holder = k["stats_holder"] = {}
        said = ""; roles = [m.get("role") for m in k.get("messages") or []]; t0 = time.time(); first = None
        if FORCE:
            text = FORCE.pop(0); holder["stats"] = {"finish_reason": "stop", "usage": {"prompt_tokens": 1700, "completion_tokens": len(text) // 4, "total_tokens": 1700 + len(text) // 4}}
            source = lambda *x, **k: iter([text])
        else: source = real
        try:
            for chunk in source(*x, **k):
                if first is None and isinstance(chunk, str) and chunk: first = time.time() - t0
                if isinstance(chunk, str): said = chunk if chunk.startswith(said[:200]) else said + chunk
                yield chunk
        finally:
            LIVE["depth"] -= 1; t = ((holder.get("stats") or {}).get("timings") or {}); u = ((holder.get("stats") or {}).get("usage") or {})
            ROUNDS.append(dict(first=round(first, 3) if first is not None else None, secs=round(time.time() - t0, 2), last=roles[-1] if roles else None, n=len(roles), chars=len(json.dumps(k.get("messages"), default=str)), read=t.get("prompt_n"), reused=t.get("cache_n"), read_ms=round(t.get("prompt_ms") or 0), wrote=t.get("predicted_n"), wrote_ms=round(t.get("predicted_ms") or 0), prompt=u.get("prompt_tokens"), piece=said, on=ending(k.get("messages"))))
    return run
be._generate_inner = watched(be._generate_inner); be._generate_dispatched = watched(be._generate_dispatched)

def footprint():
    """Highest and present memory of the process that holds the model, in GB, as macOS accounts it (GPU buffers included)."""
    import psutil
    best = [0, 0]
    for p in psutil.Process().children(recursive=True):
        if sys.platform != "darwin": best = max(best, [p.memory_info().rss / 1e9] * 2); continue
        buf = (ctypes.c_uint64 * 60)()
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(p.pid, 4, ctypes.byref(buf)) == 0: best = max(best, [buf[2 + 28] / 1e9, buf[2 + 7] / 1e9])
    return [round(x, 3) for x in best]

PAGE_TOOLS = ["web_search", "python", "terminal", "edit_file", "view_image", "update_todos"]
WRONG = {}
class Chat:
    """The chat as the page keeps it: every request sends the whole of it, each thought beside the message it led to."""
    def __init__(self, tid, tools, hist=()):
        tid = f"{tid}-{a.ctx}-{a.side}-{SEED[0]}"; self.tid, self.tools, self.hist, self.n, self.turns, self.thoughts = tid, tools, [], 0, [], []
        studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "createdAt": 1})
        self.dir = Path(T_._get_workdir(tid)); self.dir.mkdir(parents=True, exist_ok=True)
        for m in hist: self.hist.append(dict(m)); self.row(m["role"], [{"type": "text", "text": m["content"]}])
    def row(self, role, parts, meta=None):
        self.n += 1
        studio_db.upsert_chat_message({"id": f"{self.tid}-{self.n}", "threadId": self.tid, "role": role, "content": parts, "createdAt": self.n + 1, "parentId": f"{self.tid}-{self.n - 1}" if self.n > 1 else None, **({"metadata": meta} if meta else {})})
    def ask(self, text):
        self.hist.append({"role": "user", "content": text}); self.row("user", [{"type": "text", "text": text}]); t0 = time.time(); at = len(ROUNDS)
        body = dict(model=repo, stream=True, stream_options={"include_usage": True}, messages=copy.deepcopy(self.hist), thread_id=self.tid, session_id=self.tid, permission_mode="off", bypass_permissions=False, sandbox_level=LEVEL, background_tool_calls=False, context_overflow="truncate_oldest", enable_tools=bool(self.tools), **(dict(enabled_tools=self.tools, mcp_enabled=False, auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=25, tool_call_timeout=600) if self.tools else {}), seed=SEED[0], **THINK, **SAMPLE)
        if a.page: body.update(max_tokens=a.ctx, background_tool_calls=True, **(dict(enabled_tools=PAGE_TOOLS, mcp_server_ids=[], max_tool_calls_per_message=9999) if self.tools else {}))
        if self.tid.startswith("note"): body["max_tokens"] = 700
        use = {}
        out, cur, thought, trunc, calls, args, cut, err, rnd, finish, start = [], "", "", {}, {}, {}, 0, "", None, None, 0
        def split(cur, thought):
            for m in re.findall(r"<think>(.*?)(?:</think>|$)", cur, re.S): thought += m
            return re.sub(r"<think>.*?(?:</think>|$)", "", cur, flags=re.S).strip(), thought.strip()
        def flush():
            nonlocal cur, thought
            c, t = split(cur, thought); cur = thought = ""
            if t: self.thoughts.append(t)
            return c, ({"reasoning_content": t} if t else {})
        with C.stream("POST", "/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}) as r:
            if r.status_code != 200: err = f"{r.status_code} " + r.read().decode()[:300]; print("ERR", err, flush=True)
            else:
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]": continue
                    e = json.loads(line[6:])
                    if e.get("usage"): use = e["usage"]
                    if e.get("error"): err = str(e["error"])[:300]; print("ERR", err, flush=True)
                    if e.get("context_truncated"): trunc.update(e["context_truncated"]); cut += 1
                    if e.get("type") == "tool_start": args[e["tool_call_id"]] = e.get("arguments") or args.get(e["tool_call_id"]) or {}
                    elif e.get("type") == "tool_end":
                        i = e["tool_call_id"]; calls[i] = m = {"role": "tool", "tool_call_id": i, "name": e["tool_name"], "content": str(e.get("result") or "") or "(no output)"}
                        c, t = flush(); call = {"id": i, "type": "function", "function": {"name": e["tool_name"], "arguments": json.dumps(args.get(i, {}))}}; k = (e.get("provenance") or {}).get("round_id")
                        if out and k is not None and k == rnd and not c and not t: out[start]["tool_calls"].append(call); out.append(m)
                        else: start = len(out); out += [{"role": "assistant", "content": c or None, **t, "tool_calls": [call]}, m]
                        rnd = k
                    elif e.get("type") == "tool_model_note" and e["tool_call_id"] in calls: calls[e["tool_call_id"]]["extra_content"] = {"tool_model_suffix": e["suffix"]}
                    for c in e.get("choices") or []: d = c.get("delta") or {}; cur += d.get("content") or ""; thought += d.get("reasoning_content") or ""; finish = c.get("finish_reason") or finish
        said, t = flush(); again = []
        while a.page and finish == "length" and said and not err and len(again) < 3:
            used = use.get("context_tokens") or use.get("total_tokens") or 0
            if a.page == "new" and used > a.ctx - a.ctx // 16: break  # the page's new rule
            t1, more, finish = time.time(), "", None; print("PAGE_GOES_ON used", used, flush=True)
            with C.stream("POST", "/v1/chat/completions", json=dict(body, messages=[*copy.deepcopy(self.hist), *out, {"role": "assistant", "content": said}], continue_final_message=True), headers={"X-Unsloth-Events": "1"}) as r:
                if r.status_code != 200: err = f"{r.status_code} " + r.read().decode()[:300]
                else:
                    for line in r.iter_lines():
                        if not line.startswith("data: ") or line == "data: [DONE]": continue
                        e = json.loads(line[6:]); use = e.get("usage") or use
                        if e.get("error"): err = str(e["error"])[:300]
                        for c in e.get("choices") or []: more += (c.get("delta") or {}).get("content") or ""; finish = c.get("finish_reason") or finish
            if err: print("ERR", err, flush=True)
            said += more; again.append(dict(used=used, chars=len(more), secs=round(time.time() - t1, 1), err=err[:120]))
        if said or t: out.append({"role": "assistant", "content": said or t["reasoning_content"], **t})
        self.hist += out; parts = []
        for m in out:
            if m.get("reasoning_content"): parts.append({"type": "reasoning", "text": m["reasoning_content"]})
            if m["role"] == "assistant" and m.get("content"): parts.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []: parts.append({"type": "tool-call", "toolCallId": c["id"], "toolName": c["function"]["name"], "args": json.loads(c["function"]["arguments"]), "argsText": c["function"]["arguments"], "result": calls[c["id"]]["content"]})
        self.row("assistant", parts, {"contextTruncation": trunc} if trunc else {"status": "ok"})
        used = [(m["function"]["name"], m["function"]["arguments"][:160], len(calls[m["id"]]["content"]), calls[m["id"]]["content"][:120] if calls[m["id"]]["content"].startswith(("Error", "Tool")) else "") for x in out for m in x.get("tool_calls") or []]
        self.turns.append(dict(ask=text[:80], said=said[-900:], full=len(said), empty=not said, err=err, cut=cut, fits=trunc.get("fits"), calls=used, finish=finish, usage=use, again=again, secs=round(time.time() - t0, 1), think=len("".join(m.get("reasoning_content", "") for m in out)), rounds=ROUNDS[at:]))
        self.all = "\n".join([m["content"] for m in out if m["role"] == "assistant" and m.get("content")]); return said
num = lambda s: [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", s)]
last = lambda s, v: any(abs(x - v) < 0.006 for x in num(s)[-3:])
has = lambda s, v: any(abs(x - v) < 0.006 for x in num(s))
PROJECTS = [
 ("stock.py", [("Write a file stock.py with a class Stock. add(name, qty, price) adds pieces (a second add of the same name adds to the quantity and sets the new price), remove(name, qty) takes pieces away and raises ValueError when there are not enough, total() gives the value of everything. Test it, then tell me in one sentence that it works.", ["s=Stock();s.add('a',2,3.0);s.add('a',1,4.0);assert abs(s.total()-12)<1e-6", "s=Stock();s.add('a',2,3.0)\ntry: s.remove('a',3)\nexcept ValueError: pass\nelse: raise AssertionError", "s=Stock();s.add('a',2,3.0);s.remove('a',2);assert abs(s.total())<1e-6"]),
  ("Add a method discount(name, percent): that item then counts with the lower price in total(). A later add() of the same name ends its discount.", ["s=Stock();s.add('a',2,10.0);s.add('b',1,5.0);s.discount('a',25);assert abs(s.total()-20)<1e-6", "s=Stock();s.add('a',2,10.0);s.discount('a',50);s.add('a',1,10.0);assert abs(s.total()-30)<1e-6"]),
  ("Add save(path) and a class method load(path) with JSON. Discounts must survive.", ["import os,tempfile\np=os.path.join(tempfile.mkdtemp(),'x.json');s=Stock();s.add('a',2,10.0);s.add('b',3,1.0);s.discount('a',25);s.save(p);t=Stock.load(p);assert abs(t.total()-18)<1e-6;t.add('a',1,10.0);assert abs(t.total()-33)<1e-6"]),
  ("Add report(): a list of strings 'name: qty x price' with the price after the discount and two decimals, the highest value first, equal values by name. Items with quantity 0 are left out.", ["s=Stock();s.add('b',2,5.0);s.add('a',1,10.0);s.add('c',4,10.0);s.add('d',1,1.0);s.remove('d',1);s.discount('c',50);r=s.report();assert r==['c: 4 x 5.00','a: 1 x 10.00','b: 2 x 5.00'],r"])]),
 ("weekplan.py", [("Write a file weekplan.py with parse(text) for lines like 'Mon 09:30-11:00 Chess'. It returns a list of tuples (day, start_minute, end_minute, title), start and end counted from midnight. Empty lines and lines that begin with # are skipped, any other wrong line raises ValueError. Test it, then tell me in one sentence that it works.", ["assert parse('Mon 09:30-11:00 Chess\\n\\n# x\\nTue 00:00-23:59 Long day')==[('Mon',570,660,'Chess'),('Tue',0,1439,'Long day')]", "for bad in ('Mon 9-10 X','Foo 09:00-10:00 X','Mon 25:00-26:00 X'):\n    try: parse(bad)\n    except ValueError: continue\n    raise AssertionError(bad)"]),
  ("Add clashes(entries): all pairs of titles that overlap on the same day, each pair in the order of the list. Entries that only touch do not clash.", ["e=parse('Mon 09:00-10:00 A\\nMon 10:00-11:00 B\\nMon 09:30-10:30 C\\nTue 09:00-10:00 D');assert [tuple(x) for x in clashes(e)]==[('A','C'),('B','C')],clashes(e)"]),
  ("An entry may run past midnight, like 'Mon 22:00-02:00 Party'. parse() then splits it into two entries with the same title, the second one on the next day (Sun goes on to Mon).", ["assert parse('Mon 22:00-02:00 Party')==[('Mon',1320,1440,'Party'),('Tue',0,120,'Party')]", "assert parse('Sun 23:00-01:00 X')[1]==('Mon',0,60,'X')", "e=parse('Mon 22:00-02:00 P\\nTue 01:00-03:00 Q');assert [tuple(x) for x in clashes(e)]==[('P','Q')]"]),
  ("Add hours(entries): a dict from title to the hours in total as a float, rounded to two decimals.", ["assert hours(parse('Mon 22:00-02:00 P\\nTue 09:00-09:20 Q\\nWed 09:00-09:20 Q'))=={'P':4.0,'Q':0.67}"])]),
 ("ledger.py", [("Write a file ledger.py with a class Ledger. post(date, account, amount) takes a date like '2026-03-05', a name and an amount in cents (an int, may be negative). balance(account) gives the sum in cents, 0 for an unknown account. A wrong date raises ValueError. Test it, then tell me in one sentence that it works.", ["l=Ledger();l.post('2026-03-05','x',500);l.post('2026-03-06','x',-200);assert l.balance('x')==300 and l.balance('y')==0", "l=Ledger()\nfor d in ('2026-13-01','2026-02-30','5.3.2026'):\n    try: l.post(d,'x',1)\n    except ValueError: continue\n    raise AssertionError(d)"]),
  ("balance() gets an optional second argument until, a date: only what was posted up to and including that day counts.", ["l=Ledger();l.post('2026-03-05','x',500);l.post('2026-03-06','x',-200);assert l.balance('x','2026-03-05')==500 and l.balance('x',until='2026-03-06')==300 and l.balance('x','2026-01-01')==0"]),
  ("Add transfer(date, source, target, amount). It raises ValueError when the amount is not positive or when the source would go below zero, and then nothing may change.", ["l=Ledger();l.post('2026-03-05','x',500);l.transfer('2026-03-06','x','y',200);assert (l.balance('x'),l.balance('y'))==(300,200)", "l=Ledger();l.post('2026-03-05','x',500)\nfor n in (501,0,-5):\n    try: l.transfer('2026-03-06','x','y',n)\n    except ValueError: continue\n    raise AssertionError(n)\nassert (l.balance('x'),l.balance('y'))==(500,0)"]),
  ("Add monthly(account): a list of (month, sum) like ('2026-03', 300) in the order of time, only months in which something was posted.", ["l=Ledger();l.post('2026-04-01','x',5);l.post('2026-03-05','x',500);l.transfer('2026-03-06','x','y',200);assert [tuple(m) for m in l.monthly('x')]==[('2026-03',300),('2026-04',5)]"])]),
]
def code_case(seed):
    """Each turn changes one program; hidden tests of this turn and of all turns before it."""
    c = Chat(f"code-{seed}", ["python", "terminal", "edit_file"]); name, turns = PROJECTS[seed % len(PROJECTS)]; got, tests = [], []
    for ask, new in turns:
        c.ask(ask + (f" The file is {name}." if tests else "")); tests += new; src = c.dir / name
        def run(t):
            try: return src.exists() and subprocess.run([*JAIL, sys.executable, "-c", f"from {name[:-3]} import *\n{t}"], cwd=c.dir, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(c.dir)}, capture_output=True, timeout=20).returncode == 0
            except subprocess.TimeoutExpired: return False
        got.append((sum(map(run, tests)), len(tests)))
    return c, got
def orders_case(seed):
    """A long tool run with sums worked out in the head; reading the same rules again brings Studio's own notices into the run."""
    c = Chat(f"orders-{seed}", ["terminal"]); rng = random.Random(seed * 7); d = c.dir / "orders"; d.mkdir(exist_ok=True); n = 8 if a.ctx > 6000 else 6; tot = []
    (d / "rules.txt").write_text("Rules for the orders\nAn order with a sum of 300 or more gets 10 taken off.\nAn order with an odd number of lines gets 5 added for the packing.\nBoth can apply.\n")
    for k in range(1, n + 1):
        ls = [(rng.choice(["lamp", "chair", "clock", "table", "shelf", "carpet"]), rng.randint(2, 9), rng.randint(11, 39)) for _ in range(rng.randint(3, 5))]; s = sum(q * p for _, q, p in ls); tot.append(s - 10 * (s >= 300) + 5 * (len(ls) % 2))
        (d / f"{k}.txt").write_text(f"Order {k}\n" + "".join(f"{q} x {w} at {p} each\n" for w, q, p in ls))
    s = c.ask(f"There are {n} orders, orders/1.txt to orders/{n}.txt, and orders/rules.txt. Read the rules, then one order per step with cat. After every second order read the rules again to be sure. Work out each total in your head, without a script. When you have all of them, list the total of each order, one per line as 'order N: total'.")
    got = [(sum(bool(re.search(rf"(?i)order\W*{k}\b\W[^\n]*?\b{v}\b", s)) for k, v in enumerate(tot, 1)), n)]
    s = c.ask("Which order has the highest total? Only its number."); best = max(range(n), key=lambda i: tot[i]); got.append((int(any(tot[int(x) - 1] == tot[best] for x in num(s)[-1:] if 1 <= x <= n)), 1))
    k = 2; s = c.ask(f"What was the sum of order {k} before the rules were applied? Only the number."); raw = sum(int(m[0]) * int(m[1]) for m in re.findall(r"(\d+) x \w+ at (\d+)", (d / f"{k}.txt").read_text())); got.append((int(last(s, raw)), 1))
    s = c.ask(f"Order {n} is cancelled. What do the other orders come to together? Only the number."); got.append((int(last(s, sum(tot[:-1]))), 1)); return c, got
def thought_case(seed):
    """The question after next asks for something the answer did not say, only the thought before it; the last one can be known from nowhere else."""
    c = Chat(f"thought-{seed}", []); rng = random.Random(seed * 13); got = []
    for t in range(3):
        x, y, z, u, v, w = (rng.randint(23, 89) for _ in range(6)); A, D = x * y + z, u * v - w
        s = c.ask(f"A is {x} times {y} plus {z}. B is {u} times {v} minus {w}. Which one is larger? Answer only with the letter, not with the numbers."); got.append((int(bool(re.findall(r"\b[AB]\b", s)) and re.findall(r"\b[AB]\b", s)[-1] == ("A" if A > D else "B")), 1))
        s = c.ask("And by how much do they differ? Only the number."); got.append((int(last(s, abs(A - D))), 1))
    c.ask("Pick a secret number with four digits for a guessing game and keep it in your thoughts. Do not tell me the number yet, just say: ready."); before = " ".join(c.thoughts[-1:])
    s = c.ask("I give up. Which number did you pick?"); picks = [x for x in re.findall(r"\b\d{4}\b", s)]; got.append((int(bool(picks) and picks[-1] in before), 1)); return c, got
def plain_case(seed):
    """Sums in a chat without tools, each turn builds on the one before."""
    c = Chat(f"plain-{seed}", []); rng = random.Random(seed * 17); got = []; n, p, h, q = rng.randint(12, 30), rng.randint(6, 19), rng.randint(3, 8), rng.randint(20, 60)
    def q1(text, v): got.append((int(last(c.ask(text + " Give the final number in the last line."), v)), 1))
    cost = n * p; q1(f"A club buys {n} shirts at {p} euros each. What do they cost?", cost); fee = cost + q; q1(f"Printing adds {q} euros for the whole order. What is it now?", fee)
    have = h * 10; q1(f"The club has {have} euros in the till and every one of its {n} members pays 9 euros. How much is missing for the shirts with printing? A negative number means money is left.", fee - have - 9 * n)
    m = n + 6; q1(f"Six more members join, they get a shirt and pay 9 euros too. Printing stays the same. How much is missing now?", m * p + q - have - 9 * m)
    q1("What would each member have to pay so that nothing is missing? Round to two decimals.", round((m * p + q - have) / m, 2)); q1("The shop takes 10 percent off the shirts, but not off the printing. What would each member have to pay now so that nothing is missing? Round to two decimals.", round((m * p * 0.9 + q - have) / m, 2)); return c, got

# --- tasks of temp chats: from compact_model_eval, own questions for each seed
WEB, CODE = ["web_search"], ["web_search", "python", "terminal", "edit_file"]
VAR = {}
def task_case(name, seed):
    if seed not in VAR: t = CM.build_tasks(fixture, seed); VAR[seed] = (t, dict(CM.FILES), dict(CM.CHECKS))
    tasks, files, checks = VAR[seed]; pages, q, facts, hist = tasks["lists6" if name == "followup" else name]; PAGES.clear(); PAGES.update(pages)
    c = Chat(f"{name}-{seed}", WEB if pages or not (name in files or name in ("six_commands", "followup")) else CODE, hist); listed = files.get("lists6" if name == "followup" else name, {})
    for f, text in listed.items(): f = c.dir / f; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(text)
    s = c.ask(q); flat = CM.norm(re.sub(r"(?<=\d)[,\u202f\u00a0](?=\d{3}(?!\d))", "", s)); got = [(int(any(CM.norm(v) in flat for v in w.split("|"))), 1) for _, w, _ in facts]
    if name in ("longsay", "longcall"): got = [(checks[name](s, str(c.dir))["lines"][0], 420)]; got = [(round(got[0][0] / 42), 10)]
    if name == "correction": got.append((int(bool(checks[name](s, str(c.dir))["set_right"])), 1))
    if name == "followup":
        best = max(facts, key=lambda f: int(f[1])); s = c.ask("Which of these files has the highest total? Answer with the file name only."); got.append((int(best[0].split("/")[1] in s and sum(f[0].split("/")[1] in s for f in facts) == 1), 1))
        s = c.ask(f"What is the total in {facts[1][0]}? Only the number."); got.append((int(facts[1][1] in s.replace(",", "")), 1))
        s = c.ask("Write the file names again, from the lowest total to the highest, one per line, without reading them again."); order = [f[0].split("/")[1] for f in sorted(facts, key=lambda f: int(f[1]))]; at = [s.find(x) for x in order]; got.append((int(min(at) >= 0 and at == sorted(at)), 1))
    return c, got
NOTE = "\u2063This call did not run, because it was written as plain text."
NOTES = dict(noteA=NOTE, noteB=NOTE + ' To call a tool, begin your reply with <|python_tag|> and write the JSON right behind it, like this: <|python_tag|>{"name": "python", "parameters": {"code": "print(1)"}}', noteC=NOTE + ' To call a tool, write the JSON between <tool_call> and </tool_call>, like this: <tool_call>{"name": "python", "arguments": {"code": "print(1)"}}</tool_call>')
def note_case(kind):
    def run(seed):
        d = json.load(open(HERE / "note_points.json")); c = Chat(f"{kind}-{seed}", CODE, [dict(role="user", content=d["ask"]), dict(role="assistant", content=d["points"][seed - 1])])
        s = c.ask(NOTES[kind]); return c, [(int("420. item-420 has code 1260" in s), 1)]
    return run
def job_case(k):
    """One question that only a program can answer, about files of the chat."""
    def run(seed):
        import hashlib, datetime as D
        c = Chat(f"job{k}-{seed}", CODE); g = random.Random(seed * 101 + k); d = c.dir; w = lambda f, t: ((d / f).parent.mkdir(parents=True, exist_ok=True), (d / f).write_text(t)); nums = [g.randint(100, 9999) for _ in range(180)]; test = None
        if k == 1: rows = [(g.choice(["pen", "ink", "pad"]), g.randint(1, 40), g.randint(2, 99)) for _ in range(150)]; w("sales.csv", "item,qty,price\n" + "".join(f"{x},{y},{z}\n" for x, y, z in rows)); q, v = "The file sales.csv has the columns item, qty and price. What is the sum of qty times price over all rows?", sum(y * z for _, y, z in rows)
        if k == 2: ls = [f"{g.randint(0, 23):02}:{g.randint(0, 59):02} {g.choice(['INFO', 'WARN', 'ERROR', 'DEBUG'])} job {g.randint(1, 99)}" for _ in range(400)]; w("app.log", "\n".join(ls) + "\n"); q, v = "How many lines of the file app.log contain the word ERROR?", sum("ERROR" in x for x in ls)
        if k == 3: t = f"parcel-{g.randint(1000, 9999)}"; q, v = f"What are the first 8 characters of the SHA-256 hash (hex) of the text {t} (without a line break)?", hashlib.sha256(t.encode()).hexdigest()[:8]
        if k == 4: x, y, z = g.randint(12, 99), g.randint(120, 300), g.randint(10007, 99991); q, v = f"What is {x} to the power of {y}, modulo {z}?", pow(x, y, z)
        if k == 5: n = g.randint(31000, 49000); q, v = f"How many prime numbers are smaller than {n}?", sum(all(i % j for j in range(2, int(i ** .5) + 1)) for i in range(2, n))
        if k == 6:
            sizes = {f"box/{n}.dat": g.randint(100, 5000) for n in g.sample(["ash", "elm", "fir", "oak", "yew", "bay", "fig", "nut"], 6)}
            for f, n in sizes.items(): w(f, "x" * n)
            q, v = "Which file in the folder box is the largest? Answer with its name.", max(sizes, key=sizes.get)[4:-4]
        if k == 7: w("numbers.txt", "\n".join(map(str, nums)) + "\n"); q, v = "The file numbers.txt has one number per line. Sorted from small to large, which number is at position 17 (the first one is position 1)?", sorted(nums)[16]
        if k == 8: x = D.date(g.randint(1950, 1990), g.randint(1, 12), g.randint(1, 28)); y = D.date(g.randint(2000, 2024), g.randint(1, 12), g.randint(1, 28)); q, v = f"How many days are there from {x} to {y}?", (y - x).days
        if k == 9: nums = nums[:151]; w("numbers.txt", "\n".join(map(str, nums)) + "\n"); q, v = "The file numbers.txt has one number per line. What is their median?", sorted(nums)[75]
        if k == 10:
            t = f"K{g.randint(1000, 9999)}"; names = [f"notes/{n:02}.txt" for n in range(10, 40)]; v = g.choice(names)[6:-4]
            for f in names: w(f, f"code K{g.randint(10, 999)}\n" + (f"code {t}\n" if f[6:-4] == v else ""))
            q = f"One of the files in the folder notes contains the code {t}. Which one? Answer with the file name."
        if k == 11: ws = [g.choice("ba be bi bo da de di do ka ke ki ko la le li lo ma me mi mo".split()) + g.choice(["n", "r", "s", "t", "l"]) for _ in range(300)]; w("words.txt", " ".join(ws) + "\n"); q, v = "How many different words are in the file words.txt?", len(set(ws))
        if k == 12: n = g.randint(30, 60); q, v = f"Create the file squares.txt with the squares of the numbers from 1 to {n}, one per line and nothing else.", None; test = lambda: (d / "squares.txt").exists() and (d / "squares.txt").read_text().split() == [str(i * i) for i in range(1, n + 1)]
        said = c.ask("Use the python or the terminal tool for this. " + q); return c, [(int(bool(test()) if test else bool(re.search(rf"(?<![\w]){v}(?![\d])", re.sub(r"(?<=\d),(?=\d{3})", "", said)))), 1)]
    return run
CASES = dict(orders=orders_case, thought=thought_case, code=code_case, plain=plain_case)
def show_case(seed):
    c = Chat(f"show-{seed}", CODE); said = c.ask("Show me the JSON of a terminal call that lists files."); return c, [(int('"name"' in said and "{" in said), 1)]
CASES["showjson"] = show_case
RETRY = json.load(open(HERE / "retry_points.json")) if (HERE / "retry_points.json").exists() else []
def retry_case(n):
    def run(_seed):
        x = RETRY[n]; FORCE[:] = [x["pieces"][0]]; out = job_case(int(x["case"][3:]))(x["seed"]); FORCE.clear(); return out
    return run
CASES.update({f"retry{n}": retry_case(n) for n in range(len(RETRY))})
CASES.update({k: note_case(k) for k in NOTES}); CASES.update({f"job{k}": job_case(k) for k in range(1, 13)})

# --- sandbox: the strict one where it works on this machine, else the page's other level; the same choice for both sides
def level():
    for lv in ("high", "low"):
        try: got = str(T_.execute_tool("terminal", {"command": "echo probe-$((40+2)); python3 -c 'print(6*7)'"}, session_id="probe", tool_execution_mode={"high": "auto", "low": "software"}[lv]))
        except Exception as e: got = repr(e)
        print("SANDBOX", lv, repr(got[:200]), flush=True)
        if "probe-42" in got: return lv
    return "high"
LEVEL, SEED = level(), [1]
from state import tool_approvals as AP_
def allow():
    """The user of the page: allows each call Studio asks about, at once."""
    while True:
        with AP_._lock: open_ = [x for x in AP_._pending.values() if x["decision"] is None and not x["event"].is_set()]
        for x in open_: x["decision"] = "allow"; x["event"].set(); print("ALLOWED", flush=True)
        time.sleep(0.2)
threading.Thread(target=allow, daemon=True).start()
if sys.platform == "darwin":  # added by the Mac: an allowed call opens no real file or folder outside the test folder, and nothing runs without the strict sandbox
    assert LEVEL == "high" and "guard-42" in str(T_.execute_tool("terminal", {"command": "echo guard-$((40+2))"}, session_id="probe", tool_execution_mode="required")), "GUARD: the strict sandbox does not work here"
    ROOT_, GRANT_ = os.path.realpath(OUT.parent.parent), T_._vetted_host_grant
    def grant_inside(path, writing):
        g = GRANT_(path, writing)
        if g is None or os.path.realpath(g).startswith(ROOT_ + os.sep): return g
        print("GUARD kept closed", "write" if writing else "read", flush=True)
    T_._vetted_host_grant = grant_inside
try:
    from core.rag import embeddings as EM_
    print("EMBEDDER", len(EM_.encode(["warm up"])[0]), flush=True)
except Exception as e: print("EMBEDDER missing", repr(e)[:200], flush=True)
if a.gguf:
    from huggingface_hub import hf_hub_download
    from core.inference.llama_cpp import GgufLoadIntent
    from core.inference.chat_templates import resolve_effective_chat_template_override as own
    be = R.get_llama_cpp_backend(); path = hf_hub_download(repo, a.gguf); be._iter_text_cancellable = heard(be._iter_text_cancellable)
    ok = be.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1, chat_template_override=own(model_identifier=repo, user_override=None))); entry = dict(context_length=be._effective_context_length)
    print("LOADED", ok, repo, "window", entry["context_length"], "gpu", getattr(be, "_gpu_offload_active", None), "tree", O_.__file__, flush=True); assert ok
    flags = dict(supports_reasoning=getattr(be, "supports_reasoning", False), reasoning_effort_default=getattr(be, "_reasoning_effort_default", None), supports_preserve_thinking=be.supports_preserve_thinking, preserve_thinking_default=be.preserve_thinking_default, supports_tools=getattr(be, "supports_tools", None))
else:
    ok = be.load_model(ModelConfig.from_identifier(repo), max_seq_length=a.ctx); entry = be.models.get(be.active_model_name) or {}
    print("LOADED", ok, repo, "window", entry.get("context_length"), "is_mlx", entry.get("is_mlx"), "tree", O_.__file__, flush=True)
    if not ok or not (entry.get("is_mlx") or a.any_engine): put(dict(loaded=False, err="not loaded as an MLX model")); print("FATAL not an MLX model", flush=True); os._exit(3)
    flags = R._sf_rendered_features(be, entry); flags = flags[0] if isinstance(flags, tuple) else flags
effort = flags.get("reasoning_effort_default"); got = resolve_effective_sampling(repo, {k: None for k in SAMPLING_FIELD_NAMES}, thinking=a.think); SAMPLE = {k: got[k] for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty") if got.get(k) is not None}
THINK = {**({"enable_thinking": a.think, **({"reasoning_effort": effort} if effort and a.think else {})} if flags.get("supports_reasoning") else {}), **({"preserve_thinking": bool(flags.get("preserve_thinking_default"))} if flags.get("supports_preserve_thinking") else {})}
print("SENT", THINK, SAMPLE, "tools", flags.get("supports_tools"), flush=True)
for _ in range(60):  # a fresh home answers 503 until its local models are listed
    r = C.post("/v1/chat/completions", json=dict(model=repo, messages=[{"role": "user", "content": "Say hi."}], stream=False, max_tokens=20, **{k: v for k, v in THINK.items() if k == "enable_thinking"}))
    if r.status_code != 503: break
    time.sleep(3)
print("FIRST", r.status_code, r.text[:200], flush=True); put(dict(loaded=True, window=entry.get("context_length"), sample=SAMPLE, sent=THINK, level=LEVEL, load_secs=round(time.time() - T0, 1)))
for item in a.plan.split(","):
    case, seed, samp = (item.split(":") + ["0"])[:3]; seed = int(seed); samp = int(samp) or seed
    if (case, seed, samp) in there: continue
    if time.time() - T0 > a.budget_min * 60: print("BUDGET reached at", item, flush=True); break
    NOW.write_text(json.dumps(dict(case=case, seed=seed, samp=samp))); faulthandler.dump_traceback_later(a.limit + 90, exit=True); LIVE.update(late=False, cancel=None); ROUNDS.clear(); SEED[0] = samp; t0 = time.time(); stop = threading.Event()
    def late():  # from the limit on, every request of this chat is ended as the page's Stop does
        if stop.wait(a.limit): return
        LIVE["late"] = True
        while not stop.wait(1):
            if LIVE["cancel"] is not None: LIVE["cancel"].set()
    threading.Thread(target=late, daemon=True).start()
    try: c, got = CASES[case](seed) if case in CASES else task_case(case, seed); err = "; ".join(t["err"] for t in c.turns if t["err"])
    except Exception as e: c, got, err = None, [(0, 1)], repr(e)[:400]
    stop.set(); faulthandler.cancel_dump_traceback_later(); NOW.unlink(missing_ok=True); turns = c.turns if c else []; peak, live = footprint()
    rs = [r for t in turns for r in t["rounds"]]; after = [r["first"] for t in turns for r in t["rounds"][1:] if r["first"] is not None]
    row = dict(case=case, seed=seed, samp=samp, right=sum(g[0] for g in got), of=sum(g[1] for g in got), got=got, secs=round(time.time() - t0, 1), late=LIVE["late"], err=err, empty=sum(t["empty"] for t in turns), leak=[x for t in turns for x in CM.LEAK.findall(t["said"])][:4], calls=sum(len(t["calls"]) for t in turns), cuts=sum(t["cut"] for t in turns), after_tool=statistics.median(after) if after else None, read=sum(r["read"] or 0 for r in rs), reused=sum(r["reused"] or 0 for r in rs), wrote=sum(r["wrote"] or 0 for r in rs), wrote_ms=sum(r["wrote_ms"] or 0 for r in rs), peak_gb=peak, live_gb=live, turns=turns)
    put(row); print("ROW", {k: row[k] for k in ("case", "seed", "samp", "right", "of", "secs", "late", "err", "empty", "calls", "cuts", "after_tool", "read", "reused", "wrote", "peak_gb")}, "requests", len(rs), flush=True)
try: be.unload_model() if a.gguf else be.unload_model(be.active_model_name)
except Exception as e: print("UNLOAD", repr(e)[:200], flush=True)
import psutil
for p in psutil.Process().children(recursive=True): p.kill()
print("CHATS_DONE", flush=True); os._exit(0)
