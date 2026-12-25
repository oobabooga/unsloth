"""The always-on agent end to end with a scripted model: does what it was told survive compaction, saved or not?
usage: battery.py --backend B --tok DIR --ctx 8192 [--fill 0..1] [--work 14] [--dump DIR]"""
import argparse, asyncio, contextlib, copy, json, os, re, sys, tempfile, threading, time, types
ap = argparse.ArgumentParser()
for k, d in dict(backend=None, tok=None, ctx=8192, fill=0.0, work=14, chars=6000, dump="", out="", policy="", job=0, night=0, state=0).items(): ap.add_argument("--" + k, default=d, type=type(d) if d is not None else str)
a = ap.parse_args(); a.backend, a.tok = os.path.abspath(a.backend), os.path.abspath(a.tok); a.dump = a.dump and os.path.abspath(a.dump); a.out = a.out and os.path.abspath(a.out)
home = tempfile.mkdtemp(prefix="battery_", dir=os.environ["CLAW_TMP"]); os.makedirs(home + "/user"); os.environ.update(HOME=home + "/user", USERPROFILE=home + "/user", UNSLOTH_STUDIO_HOME=home, UNSLOTH_STUDIO_PROJECTS_HOME=home + "/projects")
os.chdir(a.backend); sys.path.insert(0, a.backend)
import jinja2
from tokenizers import Tokenizer
T = Tokenizer.from_file(a.tok + "/tokenizer.json"); env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
def boom(m): raise ValueError(m)
env.globals["raise_exception"] = boom; template = open(a.tok + "/chat_template.jinja", encoding="utf-8").read(); TPL = env.from_string(template)
ntok = lambda s: len(T.encode(s, add_special_tokens=False).ids)
def render(messages, tools=None):
    ms = copy.deepcopy(messages)
    for m in ms:
        if isinstance(m.get("content"), list): m["content"] = "\n".join(p.get("text") or "" for p in m["content"])
        for c in m.get("tool_calls") or []:
            if isinstance(c["function"].get("arguments"), str): c["function"]["arguments"] = json.loads(c["function"]["arguments"] or "{}")
    return TPL.render(messages=ms, tools=tools or None, add_generation_prompt=True, enable_thinking=False)
from core.claw import config as CC, service as S, store, workspace
from core.claw.channels.base import Inbound
from core.claw.models import ModelKeeper
from core.inference import llama_cpp as L
import routes.inference as R
from storage import studio_db
b = L.LlamaCppBackend.__new__(L.LlamaCppBackend); tmp = L.LlamaCppBackend()
b.__dict__.update({k: v for k, v in tmp.__dict__.items()})
b._process, b._healthy, b._port, b._api_key, b._effective_context_length = types.SimpleNamespace(poll=lambda: None, pid=0, returncode=None), True, 48847, None, a.ctx
b._supports_reasoning = b._reasoning_always_on = b._supports_preserve_thinking = False; b._reasoning_style, b._chat_template, b._supports_tools = "enable_thinking", template, True
b._model_identifier = b._hf_repo = "fake-model"; b._context_length = a.ctx
b._crash_reload_done = threading.Event(); b._crash_reload_done.set()
C = type(b)
for name, value in dict(is_loaded=True, supports_tools=True, is_vision=False, context_length=a.ctx, model_identifier="fake-model").items():
    setattr(C, name, property(lambda self, v=value: v))
def counted(messages, system=None, tools=None, *x, **k):
    try: return ntok(render(([{"role": "system", "content": system}] if system else []) + list(messages), tools))
    except (ValueError, jinja2.TemplateError) as e: raise RuntimeError("llama-server could not render the chat template") from e
b.count_chat_tokens = counted
b._maybe_recover_from_mtp_crash = lambda *x, **k: False
R.get_llama_cpp_backend = lambda *x, **k: b; L_calls = []; state = {"n": 0}
from core.inference import tools as T_
import functools
real_tool = T_.execute_tool
@functools.wraps(real_tool)
def execute(name, arguments, *x, result_budget_tokens=None, **k):
    """No sandbox here: a terminal call prints its log, cut to the room left exactly as Studio cuts it."""
    if name != "terminal": return real_tool(name, arguments, *x, result_budget_tokens=result_budget_tokens, **k)
    import contextvars; tag = re.search(r"log (\d+)", arguments["command"])[1]; text = "\n".join(f"log {tag} line {i}: worker finished step {i * 7} without errors" + (f"\nALERT disk {ALERTS[int(tag)]} is failing" if a.job and i == 40 else "") for i in range(a.chars // 55))
    def cut(): T_._REQUEST_RESULT_BUDGET.set(result_budget_tokens); return T_._truncate(text, workdir=home)
    out = contextvars.copy_context().run(cut); STATS.append((result_budget_tokens, len(text), len(out))); return out
T_.execute_tool = execute; STATS = []; ALERTS = [f"Q{(k * 7919 + 1234) % 9000 + 1000}" for k in range(100)]
sse = lambda d, fin=None: "data: " + json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": fin}]}) + "\n"
PREFIX = re.compile(r"^\[\w+ \d{4}-\d\d-\d\d \d\d:\d\d [^\]\n]*\]\n", re.M)
text_of = lambda m: m["content"] if isinstance(m.get("content"), str) else "\n".join(p.get("text") or "" for p in m.get("content") or [])
def asked(text): p = list(PREFIX.finditer(text)); return text[p[-1].end():].strip() if p else text.strip()
def scripted(payload):
    """The model: does what the newest owner message says, one tool call at a time, and answers from what it can see."""
    ms = payload["messages"]; tools = {t["function"]["name"] for t in payload.get("tools") or []}; txt = render(ms, payload.get("tools"))
    last = max((i for i, m in enumerate(ms) if m["role"] == "user" and PREFIX.search(text_of(m))), default=max((i for i, m in enumerate(ms) if m["role"] == "user"), default=0))
    want = asked(text_of(ms[last])); done = [m for m in ms[last + 1:] if m["role"] == "tool" and not str(m.get("tool_call_id", "")).startswith(("rag_auto_", "conv_recall_"))]
    state["n"] += 1; tot = ntok(txt); sysm = ms[0]["content"] if ms[0]["role"] == "system" else ""
    row = dict(note="[Your memory files have changed" in txt, note_text=(txt[txt.rindex("[Your memory files have changed"):][:330] if "[Your memory files have changed" in txt else ""), record="The user wrote:" in txt, n=state["n"], tok=tot, system=ntok(sysm), tools=tot - ntok(render(ms)), messages=len(ms), want=want[:60], offered=sorted(tools))
    if a.dump: open(f"{a.dump}/{state['n']:03}.txt", "w", encoding="utf-8").write(txt)
    def tool(name, **args): row["call"] = name; L_calls.append(row); return [sse({"tool_calls": [{"index": 0, "id": f"call_{state['n']}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}), sse({}, "tool_calls"), "data: [DONE]\n"]
    def say(t): L_calls.append(row); return [sse({"content": t}), sse({}, "stop"), "data: [DONE]\n"]
    if a.job and "JOB DIRECTORY" in txt:
        k = state["step"] = state.get("step", -1) + 1
        if k < a.job: return tool("terminal", command=f"cat log {k}")
        if state.get("told"): return say("Finished.")
        state["told"] = 1; body = "\n".join(text_of(x) for x in ms[1:]); found = [x for x in ALERTS[:a.job] if x in body]; row["found"] = len(found)
        return tool("job_done", notify=True, message="Failing disks: " + ", ".join(found), state="checked all logs")
    m = re.match(r"Remember for good: (.*)", want)
    if m and not done: return tool("edit_file", path="MEMORY.md", edits=[{"old_string": "## Inbox\n", "new_string": f"## Inbox\n- {m[1]}\n"}])
    m = re.match(r"Correction, replace '(.*)' with '(.*)'", want)
    if m and not done: return tool("edit_file", path="MEMORY.md", edits=[{"old_string": m[1], "new_string": m[2]}])
    m = re.match(r"Check log (\d+)", want)
    if m and not done: return tool("terminal", command=f"cat log {m[1]}")
    m = re.match(r"Question (\S+): (.*)", want)
    if m:
        fact = ANSWERS[m[1]]; convo = "\n".join(text_of(x) + json.dumps([c["function"] for c in x.get("tool_calls") or []], ensure_ascii=False) for i, x in enumerate(ms) if i and i != last); row.update(q=m[1], in_system=fact in sysm, in_chat=fact in convo)
        if os.environ.get("M_MODE") and m[1] in ("c1", "c2") and not state.get("fresh"):   # always searched in the compacted chat, and only what the search brings counts
            if not done: return tool("search_conversation", query=m[2], turn=0, end_turn=0, context=0, cursor="none", **({"role": "any"} if os.environ["M_MODE"] == "role" else {}))
            row["search_said"] = text_of(done[-1])[:700]; row["search_found"] = fact in text_of(done[-1])
            if row["search_found"]: return say(fact)
            if len(done) < 2: return tool("search_past_conversations", query=m[2])
            return say("I do not know.")
        if fact in sysm or fact in convo: return say(fact)
        order = [t for t in ("search_conversation", "search_past_conversations") if t in tools]
        mode = os.environ.get("M_MODE", ""); made_up = (dict(role="any", turn=0, end_turn=0, context=0, cursor="none") if mode == "role" else dict(turn=0, end_turn=0, context=0, cursor="none") if mode else {}) if order[len(done):] and order[len(done)] == "search_conversation" else {}
        if done: row["search_said"] = text_of(done[-1])[:300]
        if len(done) < len(order): return tool(order[len(done)], query=m[2], **made_up)
        return say("I do not know.")
    n = re.match(r"Check log (\d+)", want)
    if n and os.environ.get("M_DISTINCT"): return say(f"Log {n[1]} is fine: the worker finished all its steps.")
    return say("Done." if done or m else "Noted.")
@contextlib.contextmanager
def stream(_c, _u, payload, _e, headers=None, first_token_deadline=None): yield type("Resp", (), {"status_code": 200, "chunks": scripted(copy.deepcopy(payload)), "close": lambda s: None})()
def it(r, _e, first_token_deadline=None): yield from r.chunks
b._stream_with_retry, b._iter_text_cancellable = stream, it
if os.environ.get("M_DEBUG"):
    real_sticky = L._sticky_compaction_details
    def sticky(thread_id, branch_messages=None, *x, **k):
        out = real_sticky(thread_id, branch_messages, *x, **k)
        rows = [m for m in studio_db.list_chat_messages(thread_id) if m["role"] == "assistant"] if thread_id else []; t = L._row_truncation(rows[-1]) if rows else None; t0 = L._row_truncation(rows[-2]) if len(rows) > 1 else None
        chain = L._archive_branch_chain(rows and studio_db.list_chat_messages(thread_id) or [], branch_messages)
        show = lambda t: t and {q: (str(v)[:60]) for q, v in t.items() if q in ("fits", "checkpoint", "checkpoint_started", "boundary_messages", "boundary_anchor", "dropped_messages", "summarized", "boundary_headroom_ratio", "prompt_tokens_after")}
        print("STICKY", out, "args", x, {q: str(v)[:40] for q, v in k.items()}, "rows", len(rows), "status", [(r.get("metadata") or {}).get("generationStatus") for r in rows[-2:]], "chain", None if chain is None else len(chain), "states", len(L._compaction_branch_states(studio_db.list_chat_messages(thread_id), branch_messages)) if thread_id else None, "last", show(t), "before", show(t0), flush=True); return out
    L._sticky_compaction_details = sticky
async def ready(self): return {"ready": True, "loading": False, "model": "fake-model", "context": a.ctx, "vision": False}
ModelKeeper.model_state = ready
ModelKeeper.turn_model = lambda self, job_model=None: None
# name: (told as, question, answer, saved in memory?)
FACTS = {
    "s1": ("Remember for good: The boat is called Marigold.", "What is the boat called?", "Marigold", 1),
    "s2": ("Remember for good: The storage unit code is 7719.", "What is the storage unit code?", "7719", 1),
    "s3": ("Remember for good: Ingrid is allergic to walnuts.", "What is Ingrid allergic to?", "walnuts", 1),
    "c1": ("By the way, the plumber comes on 14 March at Ferdinand street.", "Which street does the plumber come to?", "Ferdinand", 0),
    "c2": ("I paid the gardener 385 euros yesterday.", "How much did I pay the gardener?", "385", 0),
    "c3": ("My train to Utrecht leaves from platform 11b.", "Which platform does my train to Utrecht leave from?", "11b", 0),
}
ANSWERS = {k: v[2] for k, v in FACTS.items()} | {"s2new": "8824"}
from fastapi import FastAPI
async def main():
    svc = S.ClawService(FastAPI()); cfg = CC.load_config(); cfg["timezone"] = "Europe/Berlin"; CC.save_config(cfg)
    await svc.start(owner_subject="unsloth"); events = []
    if a.fill:
        for name, cap in [*workspace.PERSONA_FILES, (workspace.MEMORY_FILE, workspace.MEMORY_CAP)]:
            line = "- The {} item of the owner's list is kept in drawer {} of the blue cabinet.\n"; have = workspace._read(name); k = 0
            while len(have) < cap * a.fill: k += 1; have += line.format(k, k * 3)
            workspace._write(name, have)
    if a.job:
        from core.claw import jobs
        print(jobs.manage({"action": "add", "name": "disks", "schedule": "daily 09:00", "deliver": "always", "goal": f"Read logs 0 to {a.job - 1} one by one and report the id of every disk an ALERT line names."}, svc.timezone))
        j = store.get_job("disks"); store.update_job(j["id"], nextRunAt=store.now_ms() - 1); svc.runner.wake.set()
        for _ in range(4000):
            runs = store.recent_runs(j["id"], 1)
            if runs and runs[0]["status"] not in ("queued", "running"): break
            await asyncio.sleep(0.05)
        found = next((r["found"] for r in L_calls if "found" in r), 0); shown = sum(s[2] > 3000 for s in STATS)
        print("RUN", {k: runs[0].get(k) for k in ("status", "outcome", "errorCode", "error")}); print(f"SUMMARY ctx {a.ctx} job over {a.job} logs: alerts reported {found}/{a.job}, logs shown almost whole {shown}/{len(STATS)}, requests {len(L_calls)}, peak {max(r['tok'] for r in L_calls)}, system {L_calls[0]['system']} tools {L_calls[0]['tools']}, offered {L_calls[0]['offered']}"); print("SUMMARY", STATS); await svc.stop(); return
    results = []
    async def tell(text):
        thread = store.get_state("thread_id"); n0 = state["n"]
        row = await svc.receive(Inbound(channel="studio", key=f"studio:{time.time_ns()}", text=text, sent_at=store.now_ms()))
        for _ in range(2400):
            with store.connect() as c: st = c.execute("SELECT status FROM claw_inbound WHERE id=?", (row["id"],)).fetchone()["status"]
            if st in ("done", "failed", "answered"): break
            await asyncio.sleep(0.05)
        thread = store.get_state("thread_id"); ms = studio_db.list_chat_messages(thread); reply = "".join(p.get("text") or "" for p in ms[-1]["content"] if p.get("type") == "text") if ms else ""
        print(f"[{st}] {text[:58]!r} -> {reply[:90]!r} requests {state['n'] - n0} last prompt {L_calls[-1]['tok'] if L_calls else 0}", flush=True); return st, reply
    async def ask(tag, key, q):
        st, reply = await tell(f"Question {key}: {q}"); rows = [r for r in L_calls if r.get("q") == key][-3:]; first = rows[0] if rows else {}
        results.append(dict(when=tag, key=key, ok=ANSWERS[key] in reply, status=st, seen_first=bool(first.get("in_system") or first.get("in_chat")), where="memory" if first.get("in_system") else "chat" if first.get("in_chat") else "search" if ANSWERS[key] in reply else "nowhere", calls=[r.get("call") for r in rows]))
    if a.night:
        import uuid
        st0, _ = await tell("Good night."); n0 = len(L_calls)
        svc.conversation.queue_deliveries([{"id": uuid.uuid4().hex, "kind": "finding", "job": "heartbeat", "jobKind": "heartbeat", "text": f"Report {i}: the export on the server is at {i} percent and the disk of machine {i} has {i * 3} GB left. " * 3, "files": [], "at": store.now_ms()} for i in range(a.night)]); svc.lane.wake.set(); await asyncio.sleep(1)
        st, r = await tell("Good morning. Anything new?"); st2, _ = await tell("Check log 1 and tell me if it is fine.")
        if a.state:
            from core.claw import jobs
            jobs.manage({"action": "add", "name": "disks", "schedule": "daily 09:00", "deliver": "always", "goal": "Read log 0 and report."}, svc.timezone); workspace.write_job_state("disks", "- machine 12 was fine at 04:00\n" * (a.state // 31)); j = store.get_job("disks"); a.job = 1; store.update_job(j["id"], nextRunAt=store.now_ms() - 1); svc.runner.wake.set()
            for _ in range(1200):
                runs = store.recent_runs(j["id"], 1)
                if runs and runs[0]["status"] not in ("queued", "running"): break
                await asyncio.sleep(0.05)
            print("SUMMARY job with a long state:", {k: runs[0].get(k) for k in ("status", "outcome", "errorCode", "error")})
        print(f"SUMMARY night of {a.night} reports, ctx {a.ctx}: before {st0}, morning {st} {r[:80]!r}, next {st2}, prompts {[x['tok'] for x in L_calls[n0:]]}"); await svc.stop(); return
    for k in FACTS: await tell(FACTS[k][0])
    for i in range(a.work): await tell(f"Check log {i} and tell me if it is fine.")
    for k in FACTS: await ask("same chat, after work", k, FACTS[k][1])
    await tell("Correction, replace 'code is 7719' with 'code is 8824'")
    for i in range(4): await tell(f"Check log {50 + i} and tell me if it is fine.")
    await ask("after a correction", "s2new", FACTS["s2"][1])
    svc.conversation.new_thread(); state["fresh"] = 1
    for k in FACTS:
        if k != "s2": await ask("new chat", k, FACTS[k][1])
    await ask("new chat", "s2new", FACTS["s2"][1])
    print("MEMORY.md tail:", workspace._read("MEMORY.md")[-300:])
    await svc.stop(); peak = max(r["tok"] for r in L_calls)
    for r in results: print("RES", json.dumps(r))
    for tag in dict.fromkeys(r["when"] for r in results):
        rs = [r for r in results if r["when"] == tag]; print(f"SUMMARY ctx {a.ctx} fill {a.fill} | {tag}: right {sum(r['ok'] for r in rs)}/{len(rs)}, already in the prompt {sum(r['seen_first'] for r in rs)}/{len(rs)}")
    print(f"SUMMARY requests {len(L_calls)} peak prompt {peak} of {a.ctx * 3 // 4} | system {L_calls[-1]['system']} tools {L_calls[-1]['tools']} | offered {L_calls[-1]['offered']}")
    print("SUMMARY terminal results (budget tokens, characters, characters shown):", STATS)
    if a.out: json.dump(dict(results=results, rows=L_calls), open(a.out, "w"))
asyncio.run(main()); os._exit(0)
