"""Every prompt Studio sends to llama-server in scripted chats, through the real HTTP route; the model, llama-server and the tools' output are scripted.
python prefix_trace.py --tree WT --tok temp/slimI/tok/qwen35 --ctx 8192 --case saved --out X.json"""
import argparse, copy, functools, json, os, random, re, sys, tempfile, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import faulthandler, os, sys
if "--grid" not in sys.argv: faulthandler.dump_traceback_later(int(os.environ.get("HANG", "900")), exit=True)
ap = argparse.ArgumentParser()
for k, d in dict(tree="", tok="", ctx=8192, case="saved", out="", calls=14, chars=1500, policy="", think=0, seed=1, maxtok=0, fill=0, percent=0, overflow="", headroom=0.0, ratio=0.0, dump="", grid="", jobs=2).items(): ap.add_argument("--" + k, default=d, type=type(d))
a = ap.parse_args()
WS = os.environ["WORKSPACE"]; tree = a.tree if a.tree.startswith("/") else f"{WS}/{a.tree}"
home = tempfile.mkdtemp(prefix="ph_", dir=f"{WS}/temp/slimI"); os.environ["UNSLOTH_STUDIO_HOME"] = home
sys.path.insert(0, tree + "/studio/backend"); os.chdir(tree + "/studio/backend")
from core.inference import tools as T_
import routes.inference as R
from storage import studio_db
from core.rag import config, embeddings, conversation_archive
from fastapi import FastAPI
from fastapi.testclient import TestClient
print("IMPORTED", time.strftime("%H:%M:%S"), R.__file__, flush=True)
if a.grid:
    live = {}; todo = a.grid.split(); bad = 0
    while todo or live:
        while todo and len(live) < a.jobs:
            g = todo.pop(0); tok, ctx, case, *more = g.split(":"); pid = os.fork()
            if pid == 0:
                a.tok, a.ctx, a.case = f"temp/slimI/tok/{tok}", int(ctx), case
                for kv in filter(None, (more or [""])[0].split(",")): k, v = kv.split("="); setattr(a, k, type(getattr(a, k))(v))
                a.out = f"{a.out}{g.replace(':', '.').replace(',', '.')}.json"; home = tempfile.mkdtemp(prefix="ph_", dir=f"{WS}/temp/slimI"); os.environ["UNSLOTH_STUDIO_HOME"] = home
                fd = os.open(f"{WS}/{a.out[:-5]}.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC); os.dup2(fd, 1); os.dup2(fd, 2); faulthandler.dump_traceback_later(400, exit=True); break
            live[pid] = g
        else:
            pid, st = os.wait(); g = live.pop(pid); bad += bool(st); print("DONE", g, st, time.strftime("%H:%M:%S"), flush=True); continue
        break
    else: print("ALL DONE bad", bad); os._exit(0)
import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer
T = Tokenizer.from_file(os.path.join(WS, a.tok) + "/tokenizer.json"); TXT = open(os.path.join(WS, a.tok) + "/chat_template.jinja", encoding="utf-8").read()
CFG = json.load(open(os.path.join(WS, a.tok) + "/tokenizer_config.json"))
tokstr = lambda v: v if isinstance(v, str) else (v or {}).get("content", "")
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
def boom(m): raise jinja2.exceptions.TemplateError(m)
env.globals.update(raise_exception=boom, strftime_now=lambda f: time.strftime(f, time.gmtime(1766534400)))
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
TPL = env.from_string(TXT)
def render(ms, tools=None, kw=None, cont=False, gen=True):
    ms = copy.deepcopy(ms)
    for m in ms:
        for c in m.get("tool_calls") or []:
            f = c["function"]
            if isinstance(f.get("arguments"), str): f["arguments"] = json.loads(f["arguments"] or "{}")
        if m.get("content") is None: m["content"] = ""
    return TPL.render(messages=ms, tools=tools or None, add_generation_prompt=gen, bos_token=tokstr(CFG.get("bos_token")), eos_token=tokstr(CFG.get("eos_token")), **(kw or {}))
ids = functools.lru_cache(maxsize=4096)(lambda t: T.encode(t, add_special_tokens=False).ids)
PROMPTS = []; SCRIPT = {"queue": [], "n": 0, "events": []}
class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *x): pass
    def js(self, o, code=200):
        b = json.dumps(o).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.js({"status": "ok", "default_generation_settings": {"n_ctx": a.ctx}, "total_slots": 1, "chat_template": TXT} if "slots" not in self.path else [])
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or "{}")
        if self.path == "/tokenize": return self.js({"tokens": ids(body["content"])})
        if self.path in ("/apply-template", "/v1/chat/completions"):
            try: p = render(body["messages"], body.get("tools"), body.get("chat_template_kwargs"))
            except Exception as e: return self.js({"error": {"message": f"template: {e}"}}, 500)
            if self.path == "/apply-template": return self.js({"prompt": p})
            step = reply(body); PROMPTS.append(dict(turn=SCRIPT["turn"], prompt=p, body=body, reply=step, n=len(ids(p))))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            def ev(d, fin=None, **x): self.wfile.write(("data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": d, "finish_reason": fin}], **x}) + "\n\n").encode())
            if step.get("think"): ev({"reasoning_content": step["think"]})
            if step.get("text"): ev({"content": step["text"]})
            if step.get("call"): ev({"tool_calls": [{"index": 0, "id": step["id"], "type": "function", "function": step["call"]}]})
            ev({}, "tool_calls" if step.get("call") else "stop", usage={"prompt_tokens": len(ids(p)), "completion_tokens": 50, "total_tokens": len(ids(p)) + 50}); self.wfile.write(b"data: [DONE]\n\n"); return
        return self.js({"error": {"message": "no such path"}}, 404)
srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
def reply(body):
    """The next scripted step; a turn's plan is a list of calls and then a text."""
    q = SCRIPT["queue"]; can = body.get("tools") and body.get("tool_choice") != "none"
    think = "I look at what is asked and at what I know so far. " * 3 if a.think else ""
    while q and not can and "call" in q[0]: q.pop(0)
    s = dict(q.pop(0)) if q else {"text": "Done."}
    if s.get("call"): SCRIPT["n"] += 1; s["id"] = f"call{SCRIPT['n']:05d}"
    return {**s, "think": think}
import hashlib, math
config.EMBED_BACKEND = "sentence-transformers"
def vec(t): r = [b / 255 for b in hashlib.sha256(t.encode()).digest()]; n = math.sqrt(sum(x * x for x in r)); return [x / n for x in r]
embeddings.encode = lambda texts, **k: [vec(t) for t in texts]; embeddings.dim = lambda model_name=None: 32; embeddings.max_tokens = lambda model_name=None: None; embeddings.token_counter = lambda model_name=None: (lambda t: len(ids(t)))
def log(k): return "\n".join([f"2026-12-20 04:{i // 60:02}:{i % 60:02} job-{k} worker finished step {i * 7 + k} without errors" for i in range(max(1, a.chars // 66))][:-1] + [f"ALERT disk Q{(k * 7919 + 1234) % 9000 + 1000} is failing"])
real_tool = T_.execute_tool
@functools.wraps(real_tool)
def execute(name, arguments, *x, result_budget_tokens=None, **k):
    if name == "web_search": text = "\n\n---\n\n".join(f"Title: Page {i} about {arguments.get('query')}\nURL: https://example.org/{i}\nSnippet: " + "Some words on it. " * 12 for i in range(4))
    elif name == "terminal": text = log(int(re.search(r"\d+", arguments["command"])[0]))
    elif name == "python": text = "saved " + hashlib.sha256(str(arguments).encode()).hexdigest()[:8]
    else: return real_tool(name, arguments, *x, result_budget_tokens=result_budget_tokens, **k)
    import contextvars
    def cut(): T_._REQUEST_RESULT_BUDGET.set(result_budget_tokens); return T_._truncate(text, workdir=home)
    return contextvars.copy_context().run(cut)
T_.execute_tool = execute
from auth.authentication import authenticated_via_api_key, get_current_subject
if a.ratio:   # the default depth of a cut, as the environment variable sets it at import
    from core.inference import checkpoint as c1, context_window as c2, llama_cpp as c3
    for m in (c1, c2, c3): assert hasattr(m, "_COMPACTION_HEADROOM_RATIO"); m._COMPACTION_HEADROOM_RATIO = a.ratio
b = R.get_llama_cpp_backend()
if os.environ.get("PFX_DEBUG"):
    from core.inference import llama_cpp as L_, checkpoint as CP_
    rs, rf = L_._sticky_compaction_details, CP_.fit_checkpoint_context
    def ds(*x, **k): v = rs(*x, **k); st = studio_db.list_chat_messages(TID); print("STICKY", v, [(str(z.message.get("content"))[:80], z.recorded, (z.truncation or {}).get("boundary_anchor")) for z in L_._compaction_branch_states(st, x[1])], "chain", (lambda c: c and len(c))(L_._archive_branch_chain(st, x[1])), "rows", len(st), flush=True); return v
    def df(ms, **k):
        v = rf(ms, **k); print("FIT", len(ms), {q: k.get(q) for q in ("sticky_dropped", "sticky_exchanges", "replay_only", "force_reset", "max_tokens")}, {q: (v[1] or {}).get(q) for q in ("dropped_messages", "checkpoint_started", "prompt_tokens_before", "prompt_tokens_after", "boundary_exchanges", "kept_turns", "fits")}, flush=True); return v
    L_._sticky_compaction_details, CP_.fit_checkpoint_context = ds, df
class P:
    pid = os.getpid(); returncode = None
    def poll(self): return None
    def wait(self, *x, **k): return None
    def terminate(self): pass
    kill = terminate
def start(ctx):
    b._process, b._healthy, b._port, b._api_key = P(), True, srv.server_address[1], None
    b._effective_context_length = b._context_length = ctx; b._chat_template = TXT; b._supports_tools = True; b._model_identifier = "local/model"
    b._supports_reasoning = "enable_thinking" in TXT or "reasoning_effort" in TXT; b._reasoning_always_on = False; b._reasoning_style = "enable_thinking" if "enable_thinking" in TXT else "reasoning_effort"
    b._supports_preserve_thinking = "preserve_thinking" in TXT
    if not hasattr(b, "_crash_reload_done"): b._crash_reload_done = threading.Event()
    b._crash_reload_done.set()
start(a.ctx)
import atexit, shutil; atexit.register(lambda: shutil.rmtree(home, ignore_errors=True))
app = FastAPI(); app.include_router(R.router, prefix="/v1"); subj = "unsloth"
app.dependency_overrides[get_current_subject] = lambda: subj; app.dependency_overrides[authenticated_via_api_key] = lambda: a.case.startswith("api")
C = TestClient(app); TID = "thread-prefix"; HIST = []; ROWS = 0; FITS = []; ERR = []
SAVED = not a.case.startswith(("temp", "api"))
if SAVED: studio_db.upsert_chat_thread({"id": TID, "title": "t", "modelType": "base", "modelId": "local/model", "createdAt": 1})
def row(role, parts, meta=None):
    global ROWS; ROWS += 1
    if SAVED: studio_db.upsert_chat_message({"id": f"m{ROWS}", "threadId": TID, "role": role, "content": parts, "createdAt": ROWS + 1, "parentId": f"m{ROWS - 1}" if ROWS > 1 else None, **({"metadata": meta} if meta else {})})
def turn(text, plan, tools=("web_search", "python", "terminal", "edit_file", "view_image"), **over):
    """One user turn as the chat page sends it, and its reply as the page keeps it."""
    SCRIPT["turn"] = SCRIPT.get("turn", 0) + 1; SCRIPT["queue"] = list(plan)
    HIST.append({"role": "user", "content": text}); row("user", [{"type": "text", "text": text}])
    body = dict(model="local/model", stream=True, messages=[*( [{"role": "system", "content": SYSTEM}] if SYSTEM else []), *copy.deepcopy(HIST)], permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=False, context_overflow="truncate_oldest", seed=None, session_id=TID, enable_thinking=bool(a.think), max_tool_calls_per_message=60)
    if not a.case.startswith("api"): body["thread_id"] = TID
    if a.policy: body["context_policy"] = a.policy
    if a.percent: body["compaction_percent"] = a.percent
    if a.maxtok: body["max_tokens"] = a.maxtok
    if a.overflow: body["context_overflow"] = a.overflow if a.overflow != "none" else None
    if a.headroom: body["compaction_headroom_ratio"] = a.headroom
    body.update(dict(enable_tools=True, enabled_tools=list(tools)) if tools else dict(enable_tools=False)); body.update(over)
    out, cur, trunc, calls = [], {"text": "", "think": ""}, {}, {}
    def flush():
        if cur["text"].strip(): out.append({"role": "assistant", "content": cur["text"].strip()})
        cur["text"] = cur["think"] = ""
    with C.stream("POST", "/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}) as r:
        if r.status_code != 200: ERR.append((SCRIPT["turn"], r.status_code, r.read().decode()[:300])); print("ERR", ERR[-1], flush=True); return
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            e = json.loads(line[6:])
            if e.get("error"): ERR.append((SCRIPT["turn"], str(e["error"])[:300])); print("ERR", ERR[-1], flush=True)
            if e.get("context_truncated"): t = e["context_truncated"]; trunc.update(t); FITS.append(dict(turn=SCRIPT["turn"], prompt=len(PROMPTS), **{k: t.get(k) for k in ("dropped_messages", "prompt_tokens_before", "prompt_tokens_after", "checkpoint", "checkpoint_started", "fits", "carried_forward_chars", "boundary_messages", "recalled_chunks")}))
            if e.get("type") == "tool_end":
                lead = cur["text"].strip(); flush() if False else None
                calls[e["tool_call_id"]] = m = {"role": "tool", "tool_call_id": e["tool_call_id"], "name": e["tool_name"], "content": str(e.get("result") or "") or '{"result": ""}'}
                args = ARGS.pop(e["tool_call_id"], {}); out.append({"role": "assistant", "content": lead or None, "tool_calls": [{"id": e["tool_call_id"], "type": "function", "function": {"name": e["tool_name"], "arguments": json.dumps(args)}}]}); out.append(m); cur["text"] = ""
            elif e.get("type") == "tool_start": ARGS[e["tool_call_id"]] = e.get("arguments") or {}
            elif e.get("type") == "tool_model_note" and e["tool_call_id"] in calls: calls[e["tool_call_id"]]["extra_content"] = {"tool_model_suffix": e["suffix"]}
            for c in e.get("choices") or []: cur["text"] += (c.get("delta") or {}).get("content") or ""
    flush(); HIST.extend(out)
    parts = []
    for m in out:
        if m["role"] == "assistant" and m.get("content"): parts.append({"type": "text", "text": m["content"]})
        for c in m.get("tool_calls") or []: parts.append({"type": "tool-call", "toolCallId": c["id"], "toolName": c["function"]["name"], "args": json.loads(c["function"]["arguments"]), "argsText": c["function"]["arguments"], "result": calls[c["id"]]["content"]})
    row("assistant", parts, {"contextTruncation": trunc} if trunc else {"status": "ok"})
ARGS = {}; SYSTEM = "You are a careful assistant of a small bakery."
cat = lambda k: {"call": {"name": "terminal", "arguments": json.dumps({"command": f"cat logs/app-{k}.log"})}}
web = lambda q: {"call": {"name": "web_search", "arguments": json.dumps({"query": q})}}
say = lambda t: {"text": t}
filler = lambda i, n: f"Part {i}. " + " ".join(f"The oven number {j} of row {i} bakes loaves at {180 + j % 60} degrees." for j in range(n))
K = iter(range(1, 10000)); run = lambda n: [STEP(next(K)) for _ in range(n)]
code = lambda k, n: "\n".join(f"rows_{k}_{i} = load('table_{k}.csv', skip = {i * 40}, limit = 40)  # part {i} of table {k}" for i in range(max(2, n // 80)))
py = lambda k: {"call": {"name": "python", "arguments": json.dumps({"code": code(k, a.chars)})}}
edit = lambda k: {"call": {"name": "edit_file", "arguments": json.dumps({"path": f"part{k}.py", "edits": [{"old_string": "", "new_string": code(k, a.chars)}]})}}
def mixed(k):
    r = k % 5   # a read, a long script, a file, a call with a wrong name, a repeat of the read before
    return cat(k) if r == 1 else py(k) if r == 2 else edit(k) if r == 3 else {"call": {"name": "shell", "arguments": json.dumps({"command": "ls " + "x" * (a.chars // 2)})}} if r == 4 else cat(k - 4)
STEP = {"code": py, "edit": edit, "mixed": mixed}.get(a.case.split("_")[-1], cat)
talk = max(4, a.ctx // 1000)
def chat(tools=None):
    """Only text: long replies, so the window fills by the replies."""
    turn("My name is Rosalind and our budget is 4000 euros.", [say("Noted.")], tools)
    turn("Correction: the budget is 5200 euros now, and always answer in British English.", [say("Noted, 5200 euros.")], tools)
    for i in range(1, 11 if a.ctx <= 8192 else 8): turn(f"Write part {i} of the oven manual.", [say(filler(i, a.ctx // 90))], tools)
    turn("What is our budget?", [say("5200 euros.")], tools); turn("Thanks. And my name?", [say("Rosalind.")], tools)
def main():
    if a.case.split("_", 1)[-1] == "chat" : return chat()
    if a.case.split("_", 1)[-1] == "chattools": return chat(("web_search", "python", "terminal"))
    turn("My name is Rosalind and our budget is 4000 euros.", [say("Noted.")])
    turn("Correction: the budget is 5200 euros now, and always answer in British English.", [say("Noted, 5200 euros.")])
    turn("Read the logs app-1 to app-99 one by one and list every failing disk.", [*run(a.calls), say("These disks fail: Q1, Q2.")])
    turn("Which one was in the first log?", [say("Q153.")]); turn("And what is our budget?", [say("5200 euros.")])
    turn("Read some more logs.", [*run(max(3, a.calls // 2)), say("More disks fail.")]); turn("Thanks, what is my name?", [say("Rosalind.")])
    if a.case.endswith("_switch"):
        turn("Search the web for ovens.", [web("ovens"), say("Found some.")], ("web_search",)); turn("Without tools: which is best?", [say("The first.")], None); turn("With tools again: read a log.", [*run(1), say("Read.")])
        turn("Think about it now.", [say("I thought.")], enable_thinking=not a.think); turn("And now as before.", [say("Fine.")])
    if a.case.endswith("_restart"):
        start(a.ctx); b._port = srv.server_address[1]; turn("Go on after the restart.", [*run(2), say("Went on.")]); start(max(2048, a.ctx * 3 // 4)); turn("Now in a smaller window.", [*run(3), say("Went on.")]); turn("Still there?", [say("Yes.")])
    if a.case.endswith("_cap"):
        turn("Read four logs.", [*run(12), say("Read.")], max_tool_calls_per_message=4); turn("And then?", [say("Nothing.")])
if a.fill: turn("Here is the old manual. " + filler(0, a.fill), [say("Read.")])
main()
def first_diff(x, y): return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
KINDS = [("<carried_forward>", "carried block"), ("[Compacted to save room", "record"), ("conv_recall", "recall")]
READ = {}
def facts(p):
    """Of the logs read so far, how many still have their failing disk in the prompt."""
    for m in p["body"]["messages"]:
        for c in m.get("tool_calls") or []:
            k = re.search(r"app-(\d+)", str(c["function"].get("arguments")))
            if k: READ[int(k[1])] = f"Q{(int(k[1]) * 7919 + 1234) % 9000 + 1000}"
    return [sum(q in p["prompt"] for q in READ.values()), len(READ)]
rows = []; prev = None; held = last = 0
for i, p in enumerate(PROMPTS):
    t = ids(p["prompt"]); r = dict(i=i, turn=p["turn"], n=len(t), nt=len(p["body"].get("tools") or []), roles="".join(m["role"][0] for m in p["body"]["messages"]))
    ev = [f for f in FITS if f["prompt"] == i and f["dropped_messages"]]; new = any(f["checkpoint_started"] or (f["boundary_messages"], f["dropped_messages"])[0] != held and f["dropped_messages"] != last or (prev and prev["turn"] == p["turn"]) for f in ev); held, last = (ev[-1]["boundary_messages"], ev[-1]["dropped_messages"]) if ev else (held, last); fit = any(f["prompt"] == i and f["dropped_messages"] for f in FITS); r["facts"] = facts(p); r["compaction"] = new; r["cut"] = fit
    if prev is not None:
        o = ids(prev["prompt"]); lcp = first_diff(o, t); r["kept"] = lcp; r["again"] = len(o) - lcp; r["work"] = len(t) - lcp
        bare = len(ids(render(prev["body"]["messages"], prev["body"].get("tools"), prev["body"].get("chat_template_kwargs"), gen=False)))
        r["ext"] = lcp >= min(bare, len(o)) - 2
        A, B = prev["body"]["messages"], p["body"]["messages"]; j = first_diff(A, B); r["same_tools"] = prev["body"].get("tools") == p["body"].get("tools"); sysof = lambda m: [x["content"] for x in m if x["role"] == "system"][:1]
        r["up"] = sum(m["role"] == "assistant" for m in A[j:]); r["same_system"] = sysof(A) == sysof(B)
        r["broke"] = None if r["ext"] else "tools" if not r["same_tools"] else f"{j}/{len(A)} {A[j]['role']}" if j < len(A) else "template"
        if not r["ext"]: r["was"] = str(T.decode(o[max(0, lcp - 8): lcp + 25]))[:200]; r["now"] = str(T.decode(t[max(0, lcp - 8): lcp + 25]))[:200]
    rows.append(r); prev = p
brk = [r for r in rows[1:] if not r["ext"]]; calm = [r for r in brk if not r["compaction"]]
last = [r for r, q in zip(rows, PROMPTS) if r["turn"] == 3 and r["facts"][1]][-1:]
s = dict(facts_at_answer="/".join(map(str, last[0]["facts"])) if last else None, facts_mean=(lambda g: round(sum(x / y for x, y in g) / len(g), 3) if g else None)([r["facts"] for r in rows if r["facts"][1]]), ratio=a.ratio, tree=a.tree, tok=os.path.basename(a.tok), ctx=a.ctx, case=a.case, think=a.think, policy=a.policy, prompts=len(rows), sent=sum(r["n"] for r in rows), compactions=sum(r["compaction"] for r in rows), breaks_at_compaction=len(brk) - len(calm), breaks_between=len(calm), again=sum(r["again"] for r in brk), work=sum(r.get("work", r["n"]) for r in rows), system_or_tools_changed=sum(not (r["same_system"] and r["same_tools"]) for r in rows[1:]), deep=sum(r["up"] > 1 or not r["same_tools"] for r in calm), deep_again=sum(r["again"] for r in calm if r["up"] > 1 or not r["same_tools"]), steps_between=(lambda g: round(sum(g) / len(g), 1) if g else None)([y - x for x, y in zip([r["i"] for r in rows if r["compaction"]], [r["i"] for r in rows if r["compaction"]][1:])]), err=len(ERR), sha=hashlib.sha256("\0".join(p["prompt"] for p in PROMPTS).encode()).hexdigest()[:12])
if a.out: json.dump(dict(summary=s, rows=rows, fits=FITS, err=ERR, bodies=[p["body"] for p in PROMPTS] if a.dump else None), open(os.path.join(WS, a.out), "w"), indent=1, ensure_ascii=False)
print("SUM", json.dumps(s)); [print("BREAK", json.dumps({k: r.get(k) for k in ("i", "turn", "compaction", "cut", "n", "kept", "again", "broke", "same_system", "was", "now")}, ensure_ascii=False)) for r in brk]; [print("ERR", e) for e in ERR]
sys.stdout.flush(); os._exit(0)
