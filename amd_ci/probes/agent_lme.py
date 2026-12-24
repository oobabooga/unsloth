"""LongMemEval through the always-on agent with a REAL model in a small window: about 50 earlier chats per question, asked in a new chat. Only questions whose answer stands word for word in the evidence, so no judge is needed."""
import argparse, asyncio, faulthandler, functools, json, os, re, sys, tempfile, time
ap = argparse.ArgumentParser()
for k, d in dict(repo=None, file=None, ctx=8192, out=None, arm="base", n=60, seed=1, limit=240.0).items(): ap.add_argument("--" + k, default=d, type=type(d) if d is not None else str)
a = ap.parse_args(); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compact_model_eval import pin_llama_cpp
print("LLAMA_CPP", pin_llama_cpp(), flush=True)
home = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="agenthome_"); os.makedirs(home + "/user", exist_ok=True)
os.environ.update(UNSLOTH_STUDIO_HOME=home, UNSLOTH_STUDIO_PROJECTS_HOME=home + "/projects"); B = os.environ["STUDIO_BACKEND"]; os.chdir(B); sys.path.insert(0, B)
from huggingface_hub import hf_hub_download
import re as _re
shards = _re.search(r"-00001-of-(\d+)\.gguf$", a.file)
for k in range(2, int(shards[1]) + 1) if shards else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{k:05d}-of-"))
path = hf_hub_download(a.repo, a.file)
from core.claw import config as CC, service as S, store, workspace
from core.claw.channels.base import Inbound
from core.claw.models import ModelKeeper
from core.inference import llama_cpp as L, tools as T_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
from storage import studio_db
from fastapi import FastAPI
print("TREE", L.__file__, flush=True)
b = R.get_llama_cpp_backend(); ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1))
print("LOADED", ok, a.repo, "effective", b._effective_context_length, "tools", b.supports_tools, "gpu", getattr(b, "_gpu_offload_active", None), flush=True)
QUIET = dict(last=time.time(), counted=False, silences=0, denied=0); STACKS = open((a.out or "agent") + ".stacks.log", "w")
def alive(): QUIET.update(last=time.time(), counted=False)   # a request or a finished tool call: the agent is at work
CNT = T_._loaded_token_counter(a.ctx); print("LOADED counter for tool results", CNT is not None, flush=True)
PROMPTS = []; real_stream = b._stream_with_retry
def spy(client, url, payload, *x, **k): alive(); PROMPTS.append(dict(roles="".join(m["role"][0] for m in payload.get("messages") or []), tools=len(payload.get("tools") or []), chars=sum(len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or "")) for m in payload.get("messages") or []))); return real_stream(client, url, payload, *x, **k)
b._stream_with_retry = spy
import collections, datetime, random, sqlite3
CALLS = []; real_tool = T_.execute_tool
@functools.wraps(real_tool)
def execute(name, arguments, *x, **k):
    out = "No results found." if name in ("web_search", "deep_research") else real_tool(name, arguments, *x, **k); CALLS.append((name, json.dumps(arguments)[:300], str(out)[:6000])); alive(); return out
T_.execute_tool = execute
async def ready(self): return {"ready": True, "loading": False, "model": a.repo, "context": a.ctx, "vision": False}
ModelKeeper.model_state = ready; ModelKeeper.turn_model = lambda self, job_model=None: None
data = json.load(open(hf_hub_download("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json", repo_type="dataset")))
def words(t): return re.sub(r"[^a-z0-9$%.:]+", " ", str(t).lower()).strip(" .")
OK = [d for d in data if any(words(d["answer"]) in words(t["content"]) for s in d["haystack_sessions"] for t in s if t.get("has_answer"))]
random.Random(7).shuffle(OK); QS = OK[:a.n]; print("QUESTIONS", len(data), len(OK), len(QS), collections.Counter(d["question_type"] for d in QS), flush=True)
def ms(s): return int(datetime.datetime.strptime(re.sub(r" \(\w+\)", "", s), "%Y/%m/%d %H:%M").timestamp() * 1000)
async def main():
    cfg = CC.load_config(); cfg["timezone"] = "Europe/Berlin"; CC.save_config(cfg); svc = S.ClawService(FastAPI()); await svc.start(owner_subject="unsloth"); results, turns = [], []; T0 = time.time()
    async def tell(text):
        faulthandler.dump_traceback_later(2 * a.limit + 60, exit=True, file=STACKS)   # a frozen process shows where, and lets the next seed run
        t = time.time(); n = len(PROMPTS); c = len(CALLS); row = await svc.receive(Inbound(channel="studio", key=f"studio:{time.time_ns()}", text=text, sent_at=store.now_ms())); st = "?"
        while time.time() - t < a.limit:
            with store.connect() as con: st = con.execute("SELECT status FROM claw_inbound WHERE id=?", (row["id"],)).fetchone()["status"]
            if st in ("done", "failed", "answered"): break
            for r in list(svc.broker.pending()): QUIET["denied"] += 1; alive(); print("DENIED", r.tool, str(r.summary)[:160].replace("\n", " "), flush=True); await svc.broker.decide(r.key, "deny", "studio")   # nobody sits at the machine: an open request would hold every later turn for 30 minutes
            if time.time() - QUIET["last"] > 300 and not QUIET["counted"]: QUIET["counted"] = True; QUIET["silences"] += 1; print(f"SILENCE {QUIET['silences']}: 300 s without a request or a tool call", flush=True); faulthandler.dump_traceback(file=STACKS); STACKS.flush()
            await asyncio.sleep(0.2)
        if st in ("done", "failed", "answered"): alive()
        ms_ = [m for m in studio_db.list_chat_messages(store.get_state("thread_id")) if m.get("role") == "assistant"]; reply = "".join(p.get("text") or "" for p in (ms_[-1]["content"] if ms_ else []) if p.get("type") == "text")
        return st, reply, time.time() - t, len(PROMPTS) - n, CALLS[c:]
    await tell("Hello"); project = store.get_state(workspace.PROJECT_STATE_KEY); assert project
    for q, d in enumerate(QS):
        conn = studio_db.get_connection(); conn.execute("DELETE FROM chat_messages WHERE thread_id IN (SELECT id FROM chat_threads WHERE project_id=?)", (project,)); conn.execute("UPDATE chat_threads SET archived=1 WHERE project_id=?", (project,)); conn.commit(); conn.close()
        for k, (date, ses) in enumerate(zip(d["haystack_dates"], d["haystack_sessions"])):
            tid = f"{q:04x}{k:04x}-0000-4000-8000-{q:06x}{k:06x}"; t0 = ms(date)
            studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "local-model", "projectId": project, "createdAt": t0, "updatedAt": t0})
            for i, t in enumerate(ses): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": t["role"], "content": [{"type": "text", "text": t["content"]}], "createdAt": t0 + 60000 * i})
        svc.conversation.new_thread(); st, reply, secs, reqs, calls = await tell(f"[{d['question_date']}] {d['question']}"); want = words(d["answer"])
        row = dict(when=d["question_type"], key=d["question_id"], ok=want in words(reply), seen=any(want in words(c[2]) for c in calls), searched=[c[0] for c in calls], status=st, reply=reply[:500], q=d["question"], a=str(d["answer"]), secs=round(secs, 1), requests=reqs)
        results.append(row); turns.append(dict(row, calls=[(n_, x_, o_[:1500]) for n_, x_, o_ in calls])); print(f"Q {len(results)} ok={row['ok']} seen={row['seen']} [{st}] {d['question'][:70]!r} -> {reply[:90]!r} want {str(d['answer'])[:40]!r} {secs:.0f}s calls {row['searched']}", flush=True)
        json.dump(dict(arm=a.arm, repo=a.repo, ctx=a.ctx, results=results, silences=QUIET["silences"], denied=QUIET["denied"], turns=turns, secs=time.time() - T0), open(a.out, "w"), indent=1, ensure_ascii=False)
    await svc.stop(); print(f"SUMMARY ctx {a.ctx} right {sum(r['ok'] for r in results)} seen {sum(r['seen'] for r in results)} of {len(results)}", flush=True)
asyncio.run(main()); b.unload_model(); faulthandler.cancel_dump_traceback_later(); print("FINISHED silences", QUIET["silences"], "denied", QUIET["denied"], flush=True); os._exit(0)
