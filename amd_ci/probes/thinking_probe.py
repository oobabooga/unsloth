#!/usr/bin/env python3
"""Probe: chats of three to five turns with thinking on, sent to the app's own route as the chat page sends them. Each checkout uses its own tips, its own sampling
for thinking and its own default for earlier thoughts. No seed is sent to the app, as from the page; llama-server gets a new one with every request."""
import argparse, copy, faulthandler, json, os, random, re, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True, help="repo:file,repo:file"); ap.add_argument("--plan", required=True, help="ctx/ctx:case/case:seeds[:only this model] joined by ~")
ap.add_argument("--limit", type=float, default=1800, help="seconds per chat"); ap.add_argument("--job-min", type=float, default=230); ap.add_argument("--child", default="")
a = ap.parse_args(); T0 = time.time()
if a.state == "head": a.out.write_text(json.dumps(dict(state="head", rc=0, setup=["not run: only the version before is missing"], rows=[]))); sys.exit(0)
if not a.child:
    import own_stop
    from compact_model_eval import pin_llama_cpp
    end = own_stop.stop_at(a.state, a.job_min); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); pin = pin_llama_cpp(); out = a.out.resolve(); rows_file = out.with_suffix(".rows.jsonl"); setup, rc = [], 0
    work = Path(os.environ.get("AMD_CI_WORK", str(out.parent))) / f"thinkhome_{a.state}"; work.mkdir(parents=True, exist_ok=True)
    parts = [(m, c, cases, seeds) for part in a.plan.split("~") for ctxs, cases, seeds, only in [(part.split(":") + ["", ""])[:4]] for c in ctxs.split("/") for m in a.models.split(",") if only in m]
    for i, (m, ctx, cases, seeds) in enumerate(parts):
        if time.time() > end - 120: setup.append(f"BUDGET reached, not started: {m} {ctx} {cases} {seeds}"); continue
        def fresh():  # no folder or database shared by two parts
            home = work / f"run{len(list(work.iterdir()))}"; home.mkdir()
            env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), EVAL_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); return env
        cmd = [sys.executable, __file__, "--child", f"{ctx}:{cases}:{seeds}", "--state", a.state, "--checkout", str(a.checkout), "--out", str(rows_file), "--models", m, "--plan", "-", "--limit", str(a.limit), "--job-min", str((end - time.time()) / 60 / (len(parts) - i) + time.time() / 60)]
        p = own_stop.run_chats(cmd, end, fresh, rows_file); rc = rc or p.returncode
        setup += [f"{m.split(':')[0]} {ctx} {x[:600]}" for x in p.stdout.splitlines() if x.startswith(("TREE", "LOADED", "FLAGS", "BUDGET", "FATAL", "ERR"))] + ([] if p.returncode == 0 else [f"FATAL rc {p.returncode} {p.stdout[-900:]}"])
        print(f"=== {m} {ctx} {cases} {seeds} rc {p.returncode} {time.time() - T0:.0f}s\n" + "\n".join(x[:700] for x in p.stdout.splitlines() if x.startswith(("TREE", "LOADED", "FLAGS", "BUDGET", "FATAL", "ERR", "ROW")))[-30000:] + ("" if p.returncode == 0 else "\n" + p.stdout[-3000:]), flush=True)
        if p.returncode == 7: break
    rows = [json.loads(x) for x in rows_file.read_text(encoding="utf-8").splitlines()] if rows_file.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, rc=rc, setup=setup, rows=rows), ensure_ascii=False), encoding="utf-8"); sys.exit(0 if rc != 7 else 7)
CTX, CASES, SEEDS = a.child.split(":"); CTX = int(CTX); STOP_AT = a.job_min * 60  # the parent says until when: a clock time in minutes
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
from storage import studio_db
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
from compact_model_eval import build_tasks, page_sampling
from p0_evidence_trace import fixture
repo, file = a.models.split(":"); repo = repo if "/" in repo else "unsloth/" + repo; path = hf_hub_download(repo, file); b = R.get_llama_cpp_backend(); print("TREE", L_.__file__, flush=True)
from core.inference.chat_templates import resolve_effective_chat_template_override as own
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=CTX, disable_vision=True, n_parallel=1, chat_template_override=own(model_identifier=repo, user_override=None))); assert ok
KEEP = bool(b.preserve_thinking_default) if b.supports_preserve_thinking else None; SAMPLE = page_sampling(repo, True); style, effort = b.reasoning_style, getattr(b, "_reasoning_effort_default", None) or "medium"
THINK = {"reasoning_effort": effort} if style == "reasoning_effort" else {"enable_thinking": True, "reasoning_effort": effort} if style == "enable_thinking_effort" else {"thinking": {"type": "enabled"}}
if KEEP is not None: THINK["preserve_thinking"] = KEEP
CAP = getattr(L_, "DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE", None)
if CAP is None:
    try: from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE as CAP
    except ImportError: CAP = 50 if a.state == "base" else 9999
print("LOADED", repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), "style", style, "always", getattr(b, "reasoning_always_on", None), "THINK", THINK, "SAMPLING", SAMPLE, "MAX CALLS", CAP, flush=True)
if T_._loaded_token_counter(b._effective_context_length) is None: print("FATAL: results would be cut by a guess, not measured", flush=True); os._exit(3)
try:
    from core.rag import embeddings as EM_
    EM_.encode(["warm up"]); print("FLAGS EMBEDDER ok", flush=True)
except Exception as e: print("FLAGS EMBEDDER missing", type(e).__name__, str(e)[:200], flush=True)
PAGES = {}; T_._ddgs_text = lambda *x, **k: []  # no live web: an open search finds nothing, in the encyclopedia neither
T_._wikipedia_search = lambda *x, **k: []
import state.tool_approvals as TA_
DECLINED = [0]
def nobody_there():
    """Studio asks before it runs risky code. The page has a user who answers; here every question is declined at once, or the chat would wait for ever."""
    while True:
        time.sleep(0.3)
        for i, slot in list(TA_._pending.items()):
            if slot["event"].is_set(): continue
            if not TA_.resolve_tool_decision(i, "deny"): slot["decision"] = "deny"; slot["event"].set()
            DECLINED[0] += 1; print("FLAGS DECLINED", flush=True)
threading.Thread(target=nobody_there, daemon=True).start()
T_._download_page = lambda url, **k: ("text", url, PAGES[url.rstrip("/")]) if url.rstrip("/") in PAGES else "Failed to fetch URL: HTTP 404"
told, chunks, ASKED, SENT, KEPT, NUM, LATE = [], b._iter_text_cancellable, [""], [], [], [0, 0], threading.Event()
real_stream = b._stream_with_retry
def seeded(client, url, payload, *x, **k):
    """The page sends no seed. A new one for every request, the same row of them on both sides."""
    if "seed" in payload: print("FLAGS SEED sent by the app", payload["seed"], flush=True)
    NUM[1] += 1; return real_stream(client, url, {**payload, "seed": NUM[0] * 1000 + NUM[1]}, *x, **k)
b._stream_with_retry = seeded; TIPS = [0]
TOOLS_ON = [True]
def notices(response):
    """User turns Studio put behind the question of this run, and the thoughts of this run that stand before the last of them."""
    try: body = json.loads(response.request.read()); ms = body["messages"]; KEPT.append(bool((body.get("chat_template_kwargs") or {}).get("preserve_thinking")))
    except Exception: return [-1, -1]
    SENT.append(ms)
    text = lambda m: m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
    at = [i for i, m in enumerate(ms) if m["role"] == "user"]; q = max([i for i in at if ASKED[0][:60] in text(ms[i])] or at[:1] or [0]); own = [i for i in at if i > q]
    return [len(own), sum(len(m.get("reasoning_content") or "") for m in ms[q:own[-1]]) if own else 0]
over = LATE.is_set; OPEN = [0, "", 0.0]
def late():
    """The time is up: what does the open request do, and where does the app stand?"""
    LATE.set(); f = sys._current_frames(); names = {t.ident: t.name for t in threading.enumerate()}
    print("FLAGS LATE requests", NUM[1], "finished", len(told), "pieces of the open one", OPEN[0], "last piece", round(time.time() - OPEN[2], 1), "s ago", repr(OPEN[1][-330:]), flush=True)
    import traceback
    for i, x in f.items():
        st = [f"{Path(y.filename).name}:{y.lineno} {y.name}" for y in traceback.extract_stack(x) if "studio/backend" in y.filename]
        if st: print("FLAGS LATE STACK", names.get(i), " < ".join(st[::-1][:7]), flush=True)
def heard(*x, **k):
    OPEN[:] = [0, "", time.time()]; tail, found = "", None; extra = notices(x[0] if x else k.get("response")); stop = k.get("cancel_event") or (x[1] if len(x) > 1 else None)
    if stop is not None: threading.Thread(target=lambda: [LATE.wait(a.limit + 60) and stop.set()], daemon=True).start()  # the time of the chat is up
    if not TIPS[0] and SENT and CTX:
        first = json.dumps(SENT[-1][:2]); TIPS[0] = 1; print("FLAGS FIRST REQUEST", first[:2600], flush=True)
        if TOOLS_ON[0] and "Tools are available" not in first and "older turns are removed" not in first and "materially" not in first: print("FATAL: the first request has no tips", flush=True); os._exit(7)
    try:
        for text in chunks(*x, **k):
            OPEN[0] += 1; OPEN[1] = (OPEN[1] + (text if isinstance(text, str) else text.decode("utf-8", "replace")))[-900:]; OPEN[2] = time.time()
            tail = (tail + (text if isinstance(text, str) else text.decode("utf-8", "replace")))[-6000:]; m = [re.findall(rf'"{n}":\s*([\d.]+)', tail) for n in ("cache_n", "prompt_n", "prompt_ms", "predicted_n")]
            if m[1]: found = [float((v or ["0"])[-1]) for v in m]
            yield text
    finally:
        if found: told.append(found + extra)
b._iter_text_cancellable = heard
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False; C = TestClient(app)
class Chat:
    """The chat as the page keeps it: every request sends the whole of it, each thought beside the message it led to."""
    def __init__(self, tid, tools):
        tid = f"{tid}-{CTX}-{a.state}"; self.tid, self.tools, self.hist, self.n, self.turns, self.thoughts = tid, tools, [], 0, [], []; TOOLS_ON[0] = bool(tools)
        studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "createdAt": 1})
        self.dir = Path(T_._get_workdir(tid)); self.dir.mkdir(parents=True, exist_ok=True)
    def row(self, role, parts, meta=None):
        self.n += 1
        studio_db.upsert_chat_message({"id": f"{self.tid}-{self.n}", "threadId": self.tid, "role": role, "content": parts, "createdAt": self.n + 1, "parentId": f"{self.tid}-{self.n - 1}" if self.n > 1 else None, **({"metadata": meta} if meta else {})})
    def ask(self, text):
        if over(): self.turns.append(dict(ask=text[:80], said="", err="", skipped=True, cut=0, trunc={}, calls=0, secs=0, steps=[], think=0, breaks=0, notices=0, lost=0, notice_read=0, step_read=[])); return ""
        self.hist.append({"role": "user", "content": text}); self.row("user", [{"type": "text", "text": text}]); at, t0 = len(told), time.time()
        ASKED[0] = text; body = dict(model=repo, stream=True, stream_options={"include_usage": True}, messages=copy.deepcopy(self.hist), thread_id=self.tid, session_id=self.tid, user_message_id=f"{self.tid}-{self.n}", cancel_id=f"cancel-{self.tid}-{self.n}", permission_mode="off", bypass_permissions=False, sandbox_level="high", background_tool_calls=True, auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, tool_call_timeout=600, max_tool_calls_per_message=CAP, max_tokens=b._effective_context_length, mcp_enabled=False, mcp_server_ids=[], context_overflow="truncate_oldest", enable_tools=bool(self.tools), enabled_tools=self.tools, **THINK, **SAMPLE)
        out, cur, thought, trunc, calls, args, cut, err, rnd = [], "", "", {}, {}, {}, 0, "", None
        def split(cur, thought):
            for m in re.findall(r"<think>(.*?)(?:</think>|$)", cur, re.S): thought += m
            return re.sub(r"<think>.*?(?:</think>|$)", "", cur, flags=re.S).strip(), thought.strip()
        def flush():
            nonlocal cur, thought
            c, t = split(cur, thought); cur = thought = ""
            if t: self.thoughts.append(t)
            return c, ({"reasoning_content": t} if t else {})
        with C.stream("POST", "/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1", "x-unsloth-timezone": "UTC", "x-unsloth-timezone-offset-minutes": "0", "x-unsloth-chat-model": "1"}) as r:
            if r.status_code != 200: err = r.read().decode()[:300]; print("ERR", r.status_code, err, flush=True)
            else:
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]": continue
                    e = json.loads(line[6:])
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
                    for c in e.get("choices") or []: d = c.get("delta") or {}; cur += d.get("content") or ""; thought += d.get("reasoning_content") or ""
        said, t = flush()
        if said or t: out.append({"role": "assistant", "content": said or t["reasoning_content"], **t})
        self.hist += out; parts = []
        for m in out:
            if m.get("reasoning_content"): parts.append({"type": "reasoning", "text": m["reasoning_content"]})
            if m["role"] == "assistant" and m.get("content"): parts.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []: parts.append({"type": "tool-call", "toolCallId": c["id"], "toolName": c["function"]["name"], "args": json.loads(c["function"]["arguments"]), "argsText": c["function"]["arguments"], "result": calls[c["id"]]["content"]})
        self.row("assistant", parts, {"contextTruncation": trunc} if trunc else {"status": "ok"}); got = told[at:]
        # A step whose prompt keeps less than the request before it had (minus the answer) read earlier text again.
        self.turns.append(dict(ask=text[:80], said=said[-1500:], cut_by_test=over(), args=[[m.get('name'), json.dumps(args.get(i, {}))[:160], len(m['content'])] for i, m in calls.items()], err=err, cut=cut, trunc=dict(trunc), calls=len(calls), secs=round(time.time() - t0, 1), steps=[[int(x) for x in g] for g in got], think=len("".join(m.get("reasoning_content", "") for m in out)), breaks=sum(y[0] + 600 < x[0] + x[1] for x, y in zip(got, got[1:])), notices=sum(y[4] > x[4] for x, y in zip(got, got[1:])), lost=sum(y[4] > x[4] and y[5] > 0 for x, y in zip(got, got[1:])), notice_read=sum(int(y[1]) for x, y in zip(got, got[1:]) if y[4] > x[4]), step_read=sorted(int(y[1]) for x, y in zip(got, got[1:]) if y[4] <= x[4])))
        return said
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

TOOLS = ["python", "terminal", "edit_file", "view_image", "update_todos"]; WEB = ["web_search", *TOOLS]  # what the page switches on, with its search button on for the web cases
flat = lambda s: re.sub(r"[^a-z0-9]+", " ", re.sub(r"(?<=\d)[,\u202f\u00a0](?=\d{3}(?!\d))", "", s.lower())).strip()
holds = lambda s, v: f" {flat(v)} " in f" {flat(s)} "
def code_case(seed):
    """Each turn changes one program; hidden tests of this turn and of all turns before it."""
    c = Chat(f"code-{seed}", TOOLS); name, turns = PROJECTS[seed % len(PROJECTS)]; got, tests = [], []
    for ask, new in turns:
        c.ask(ask + (f" The file is {name}." if tests else "")); tests += new; src = max([p for p in c.dir.rglob(name) if ".trash" not in p.parts], key=lambda p: p.stat().st_mtime, default=c.dir / name)  # some models make a folder for the project
        def run(t):
            try: return src.exists() and subprocess.run([sys.executable, "-c", f"from {name[:-3]} import *\n{t}"], cwd=src.parent, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(src.parent)}, capture_output=True, timeout=20).returncode == 0
            except subprocess.TimeoutExpired: return False
        got.append((sum(map(run, tests)), len(tests)))
    return c, got
def orders_case(seed):
    """A long tool run with sums worked out in the head; reading the same rules again brings Studio's own notices into the run."""
    c = Chat(f"orders-{seed}", TOOLS); rng = random.Random(seed * 7); d = c.dir / "orders"; d.mkdir(exist_ok=True); n = 8 if CTX > 6000 else 6; tot = []
    (d / "rules.txt").write_text("Rules for the orders\nAn order with a sum of 300 or more gets 10 taken off.\nAn order with an odd number of lines gets 5 added for the packing.\nBoth can apply.\n")
    for k in range(1, n + 1):
        ls = [(rng.choice(["lamp", "chair", "clock", "table", "shelf", "carpet"]), rng.randint(2, 9), rng.randint(11, 39)) for _ in range(rng.randint(3, 5))]; s = sum(q * p for _, q, p in ls); tot.append(s - 10 * (s >= 300) + 5 * (len(ls) % 2))
        (d / f"{k}.txt").write_text(f"Order {k}\n" + "".join(f"{q} x {w} at {p} each\n" for w, q, p in ls))
    s = c.ask(f"There are {n} orders, orders/1.txt to orders/{n}.txt, and orders/rules.txt. Read the rules, then one order per step with cat. After every second order read the rules again to be sure. Work out each total in your head, without a script. When you have all of them, list the total of each order, one per line as 'order N: total'.")
    got = [(sum(bool(re.search(rf"(?i)order\W*{k}\b\W[^\n]*?\b{v}\b", s)) for k, v in enumerate(tot, 1)), n)]
    s = c.ask("Which order has the highest total? Only its number."); best = max(range(n), key=lambda i: tot[i]); got.append((int(any(tot[int(x) - 1] == tot[best] for x in num(s)[-1:] if 1 <= x <= n)), 1))
    k = 2; s = c.ask(f"What was the sum of order {k} before the rules were applied? Only the number."); raw = sum(int(m[0]) * int(m[1]) for m in re.findall(r"(\d+) x \w+ at (\d+)", (d / f"{k}.txt").read_text())); got.append((int(last(s, raw)), 1))
    s = c.ask(f"Order {n} is cancelled. What do the other orders come to together? Only the number."); got.append((int(last(s, sum(tot[:-1]))), 1)); return c, got
def towns_case(seed):
    """Two times three long pages, then questions about all six."""
    pages, _, facts, _ = build_tasks(fixture, seed)["six_sites"]; PAGES.clear(); PAGES.update(pages); u, v = list(pages), {t: x for t, x, _ in facts}; names = list(v); c = Chat(f"towns-{seed}", WEB); got = []
    for k in (0, 3): s = c.ask(("Read these three reports and give the number of registered bicycles for every town: " if not k else "Now these three, the same way: ") + " ".join(u[k:k + 3]) + " ."); got.append((sum(holds(s, v[t]) for t in names[k:k + 3]), 3))
    s = c.ask("Put all six towns into one table with their numbers, the highest first."); order = sorted(names, key=lambda t: -int(v[t])); at = [flat(s).rfind(flat(v[t])) for t in order]; got.append((sum(holds(s, v[t]) for t in names) + (min(at) >= 0 and at == sorted(at)), 7))
    s = c.ask("How many more bicycles does the first town in that table have than the last one? Only the number."); got.append((int(last(s, int(v[order[0]]) - int(v[order[-1]]))), 1)); return c, got
def facts_case(seed):
    """One page longer than a small window: three winners, three others, all of them again, and one nobody asked about yet."""
    pages, _, facts, _ = build_tasks(fixture, seed)["twelve_facts"]; PAGES.clear(); PAGES.update(pages); url = next(iter(pages)); f = random.Random(seed * 19).sample(facts, 7); c = Chat(f"facts-{seed}", WEB); got = []
    for k in (0, 3): s = c.ask((f"Read {url} to the end, then tell me who won each of these: " if not k else "And who won these? ") + ", ".join(x[0] for x in f[k:k + 3]) + "."); got.append((sum(holds(s, x[1]) for x in f[k:k + 3]), 3))
    s = c.ask("List all six awards I asked about, each with its winner."); got.append((sum(holds(s, x[1]) for x in f[:6]), 6))
    s = c.ask(f"One more from the same page: who won {f[6][0]}?"); got.append((int(holds(s, f[6][1])), 1)); return c, got
def commands_case(seed):
    """Six commands in three turns whose results push each other out, then the codes of all of them."""
    _, q, facts, _ = build_tasks(fixture, seed)["six_commands"]; cmds, codes = re.findall(r"`([^`]+)`", q), [x[1] for x in facts]; assert len(cmds) == 6; c = Chat(f"commands-{seed}", TOOLS); got = []
    for k in (0, 2, 4): s = c.ask(("Run these two commands one after the other, each in its own terminal call, and read each output before the next: " if not k else "Now these two, the same way: ") + " and ".join(f"`{x}`" for x in cmds[k:k + 2]) + ". The first line of each output is a code. Tell me the two codes."); got.append((sum(holds(s, x) for x in codes[k:k + 2]), 2))
    s = c.ask("List all six codes in the order in which the commands ran."); at = [flat(s).find(x) for x in codes]; got.append((sum(x >= 0 for x in at) + (min(at) >= 0 and at == sorted(at)), 7))
    k = random.Random(seed).randrange(4); s = c.ask(f"What was the code of command number {k + 1}? Only the code."); got.append((int(holds(s, codes[k])), 1)); return c, got
def hotels_case(seed):
    """A limit, its correction, six long pages, and questions that need both."""
    import compact_model_eval as E
    pages, q, facts, said = build_tasks(fixture, seed)["correction"]; PAGES.clear(); PAGES.update(pages); low, high = [m["content"] for m in said if m["role"] == "user"][:2]; fits = E.CHECKS["correction"]; price = {n: int(x) for n, x, _ in facts}; names = list(price)
    text = "\n".join(pages.values()); good = [n for n in names if price[n] <= 450 and f"A night at {n} costs {price[n]} crowns, and the hotel has a pool." in text]; assert good; c = Chat(f"hotels-{seed}", WEB); got = []
    c.ask(low + " I will send you the hotels in a moment."); c.ask(high + " Wait for the hotels."); s = c.ask(q); got.append((sum(holds(s, str(price[n])) for n in names) + 2 * bool(fits(s)["set_right"]), 8))
    s = c.ask("Which of the hotels that fit is the cheapest, and what does it cost?"); best = min(good, key=price.get); got.append((int(best.lower() in s.lower() and holds(s, str(price[best]))), 1))
    s = c.ask("What was the most I could pay a night before I corrected it? Only the number."); got.append((int(last(s, float(re.search(r"at most (\d+)", low)[1]))), 1)); return c, got

ident = ("state", "model", "ctx", "case", "seed"); there = {tuple(str(json.loads(x)[k]) for k in ident) for x in a.out.read_text(encoding="utf-8").splitlines()} if a.out.exists() else set()
for seed in map(int, SEEDS.split(",")):
    for case in CASES.split("/"):
        key = dict(state=a.state, model=repo, ctx=b._effective_context_length, case=case, seed=seed)
        if tuple(str(key[k]) for k in ident) in there: continue
        if time.time() > STOP_AT: print("BUDGET at", case, seed, flush=True); continue
        now = Path(str(a.out) + ".now"); now.write_text(json.dumps(dict(key, task=case, right=0, of=0, secs=a.limit, turns=[]))); faulthandler.dump_traceback_later(a.limit + 240, exit=True)
        told.clear(); SENT.clear(); KEPT.clear(); LATE.clear(); DECLINED[0] = 0; NUM[:] = [seed * 100 + list(("code", "orders", "towns", "facts", "commands", "hotels")).index(case), 0]; timer = threading.Timer(a.limit, late); timer.start(); t0 = time.time(); err = ""
        try: c, got = globals()[case + "_case"](seed)
        finally: timer.cancel()
        faulthandler.cancel_dump_traceback_later(); T = c.turns; s = [x for t in T for x in t["steps"]]; asked = [t for t in T if not t.get("skipped")]
        row = dict(key, keep=KEEP, sampling=SAMPLE, timeout=LATE.is_set(), right=sum(g[0] for g in got), of=sum(g[1] for g in got), got=got, secs=round(time.time() - t0, 1), slowest=max([t["secs"] for t in T] or [0]), read=sum(x[1] for x in s), cached=sum(x[0] for x in s), read_s=round(sum(x[2] for x in s) / 1000, 1), wrote=sum(x[3] for x in s), requests=len(s), calls=sum(t["calls"] for t in T), declined=DECLINED[0], cuts=sum(t["cut"] for t in T), turns_cut=sum(t["cut"] > 0 for t in T), breaks=sum(t["breaks"] for t in T), errs=sum(bool(t["err"]) for t in T), silent=sum(not t["said"] and not t["cut_by_test"] for t in asked), asked=len(asked), notices=sum(t["notices"] for t in T), lost=sum(t["lost"] for t in T), kept=sum(KEPT), top=max([x[0] + x[1] for x in s] or [0]), turns=T, hist=[{**m, "content": (m.get("content") or "")[:1500], **({"reasoning_content": m["reasoning_content"][:1500]} if m.get("reasoning_content") else {})} for m in c.hist])
        with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
        now.unlink(missing_ok=True); print("ROW", json.dumps({k: row[k] for k in ("state", "ctx", "case", "seed", "right", "of", "got", "secs", "slowest", "read", "wrote", "requests", "calls", "cuts", "errs", "silent", "declined", "timeout", "top")}), flush=True)
b.unload_model(); os._exit(0)
