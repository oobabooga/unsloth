"""Diagnosis: like public_qa.py, for LongMemEval, and records the full prompts, what the chat archive holds and where the evidence turns rank. Runs the picked public questions against the real Studio server over HTTP (POST /v1/chat/completions, the fields the app sends). Only the network fetch of a page is replaced: the page text comes from the dataset."""
import argparse, hashlib, json, os, re, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
for k, d in dict(repo=None, file=None, arm="before", part="A", out=None, effort="", cells="").items(): ap.add_argument("--" + k, default=d)
ap.add_argument("--limit", type=float, default=300); ap.add_argument("--budget-min", type=float, default=95); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--trace", type=int, default=3)
a = ap.parse_args(); START = time.time()

def pin():
    import glob
    if os.environ.get("UNSLOTH_LLAMA_CPP_PATH"): return os.environ["UNSLOTH_LLAMA_CPP_PATH"]
    py_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))))
    for root in (os.environ.get("INSTALL_STUDIO_HOME"), os.environ.get("UNSLOTH_STUDIO_HOME"), py_home, os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
        if root and glob.glob(os.path.join(root, "llama.cpp", "**", "llama-server*"), recursive=True):
            os.environ["UNSLOTH_LLAMA_CPP_PATH"] = os.path.join(root, "llama.cpp"); return os.environ["UNSLOTH_LLAMA_CPP_PATH"]
    raise SystemExit("FATAL: no installed llama-server found")
print("LLAMA_CPP", pin(), flush=True)
os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="qahome_")
sys.path.insert(1, os.environ["STUDIO_BACKEND"])
import public_data as D
def flat(t): return " ".join(re.sub(r"[^a-z0-9$%.]+", " ", str(t).lower()).split())
def pieces(t): return [p for p in (flat(x) for x in re.split(r"(?<=[.!?])\s+|\n+", t)) if len(p) > 14] or [flat(t)]
RAW = {}
# Any of these words in the reply is right; written before the first run.
KEYS = """walnut;porto;blue;mirela;chemistry|teach;friday;wrist;fifth|5th;vegetarian|pescatarian|vegan|meat;6:40;beagle;80|eighty;1931;barn|lund;cello;fridge|refrigerator;height;screen;2019;tram;october;jansson;hail;three weeks|3 weeks;ninth|9th;bakery;harbour|harbor;allerg;third of may|may 3|3 may|3rd;neighbour|neighbor;flowerpot|flower pot;tram;finnish;cold;green;3,100|3100;salt;elm;two goals|2 goals|lost;armchair
marigold;300;tuesday;lisbon;8080;platform 4|4;heron-62-slate;4471;dove 14;june;350;okonjo;b214;biscuit;7702;2028""".split("\n")
def facts():
    """A short chat of other people's turns (LongMemEval) with one fact in it, as in the offline ranking check; then the question, in other words or in the same."""
    import random; from say import OTHER, SAME; allq = list(RAW.values()); out = []
    for kind, pairs, keys in (("other", OTHER, KEYS[0]), ("same", SAME, KEYS[1])):
        assert len(pairs) == len(keys.split(";"))
        for k, ((fact, ask), key) in enumerate(zip(pairs, keys.split(";"))):
            r = random.Random(f"other{k if kind == 'other' else 1000 + k}"); fill = [dict(role=t["role"], content=t["content"]) for x in r.sample(r.choice(allq)["haystack_sessions"], 3) for t in x if (t["content"] or "").strip()][:28]; fill = fill[1:] if fill and fill[0]["role"] == "assistant" else fill; at = 2 * r.randrange(0, max(1, len(fill) // 4))
            fill = fill[:at] + [dict(role="user", content=fact), dict(role="assistant", content="Noted.")] + fill[at:]; fill = fill[:-1] if fill[-1]["role"] == "user" else fill
            out.append(dict(id=f"{kind}{k}", kind=kind + (" choose" if k % 2 == 0 else " report"), history=fill, ask=ask, question=ask, gold=key, pages={}, evidence=[dict(role="user", text=fact)]))
    return out
def memory(part, only_evidence):
    if not RAW: RAW.update({d["question_id"]: d for d in json.load(open(D._get("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json"), encoding="utf-8"))})
    out = D.load("longmemeval", part)
    for q in out:
        d = RAW[q["id"]]; q["evidence"] = []; h = []
        for date, ses in sorted(zip(d["haystack_dates"], d["haystack_sessions"]), key=lambda x: x[0]):
            for i, t in enumerate(ses):
                if not t.get("has_answer"): continue
                q["evidence"].append(dict(role=t["role"], text=t["content"]))
                pair = ses[i:i + 2] if t["role"] == "user" else ses[max(0, i - 1):i + 1]   # the turn with its other half, as a chat has it
                h += [dict(role=x["role"], content=x["content"]) for x in pair if dict(role=x["role"], content=x["content"]) not in h]
        q["question"] = d["question"]
        if only_evidence: q["history"] = h
    return out
def holds(text, evidence):
    f = flat(text); return [round(sum(p in f for p in pieces(e["text"])) / len(pieces(e["text"])), 2) for e in evidence]
def archive(tid, q):
    """What the archive holds, and the order in which each kind of search returns the evidence: (rank, tokens, share of each evidence turn) for hits that hold some, tokens of all hits before."""
    from core.rag import conversation_archive as CA, config, retrieval, store
    from storage import rag_db
    conn = rag_db.get_connection(); scope = store.conversation_archive_scope(tid); model = config.effective_embedding_model(); r = {}
    try:
        rows = conn.execute("SELECT text, token_count FROM chunks WHERE scope=?", (scope,)).fetchall(); every = [holds(x["text"], q["evidence"]) for x in rows]
        r.update(chunks=len(rows), tokens=sum(x["token_count"] or 0 for x in rows), held=[max((e[i] for e in every), default=0) for i in range(len(q["evidence"]))])
        for name, text in (("sent", q["ask"]), ("question", q["question"])):
            for mode in ("auto", "lexical", "dense"):
                hits = CA._candidates(conn, scope, text, model, 200, tid) if mode == "auto" else retrieval.retrieve_hybrid(conn, scope, text, k=200, model_name=model, mode=mode)
                got = store.chunks_by_id(conn, [x.chunk_id for x in hits]); seen = []; size = []
                for k, x in enumerate(hits):
                    t = got[x.chunk_id]["text"]; size.append(max(1, len(t) // 4)); e = holds(t, q["evidence"])
                    if any(e): seen.append([k + 1, e])
                r[f"{name}/{mode}"] = dict(found=len(hits), evidence=seen, sizes=size[:40])
    finally: conn.close()
    return r
import uvicorn
from huggingface_hub import hf_hub_download
import main as studio_main
from auth import authentication as auth
from routes import inference as R
import core.inference.llama_cpp as L
from core.inference import tools as T
from core.inference.llama_cpp import GgufLoadIntent
from storage import studio_db
print("TREE", L.__file__, flush=True)
assert os.path.realpath(L.__file__).startswith(os.path.realpath(os.environ["STUDIO_BACKEND"])), "wrong tree"
app = studio_main.app
for f in (auth.get_current_subject, auth.get_current_subject_allow_password_change): app.dependency_overrides[f] = lambda: "unsloth"
PAGES = {}
T._download_page = lambda url, *x, **k: ("text", url, PAGES[url.rstrip("/")]) if url.rstrip("/") in PAGES else "Failed to fetch URL: HTTP 404"
T._ddgs_text = lambda *x, **k: []   # no live web: an open search finds nothing
assert callable(T._wikipedia_search); T._wikipedia_search = lambda *x, **k: []   # nor does its fallback
path = hf_hub_download(a.repo, a.file); b = R.get_llama_cpp_backend()
SENT = []; REPLIES = []; real_send, real_iter = b._stream_with_retry, b._iter_text_cancellable
def send_spy(client, url, payload, *x, **k):
    body = json.dumps(payload.get("messages"), ensure_ascii=False); SENT.append(dict(roles="".join(m["role"][0] for m in payload.get("messages") or []), chars=len(body), sha=hashlib.sha1((body + json.dumps(payload.get("tools") or [], sort_keys=True)).encode()).hexdigest()[:12], messages=json.loads(body), tools=payload.get("tools")))
    return real_send(client, url, payload, *x, **k)
def iter_spy(*x, **k):
    row = {}; REPLIES.append(row); buf = ""
    def feed(line):
        if line.startswith("data: {") and ("timings" in line or "usage" in line):
            try: e = json.loads(line[6:])
            except ValueError: return
            if e.get("timings"): row.update({q: e["timings"].get(q) for q in ("prompt_n", "cache_n", "predicted_n", "prompt_ms", "predicted_ms")})
    for chunk in real_iter(*x, **k):
        try:
            buf += chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace"); *lines, buf = buf.split("\n")
            for line in lines: feed(line.strip())
        except Exception as e: row["spy_error"] = repr(e)
        yield chunk
    feed(buf.strip())
b._stream_with_retry = send_spy; b._iter_text_cancellable = iter_spy
from core.rag import conversation_archive as CA_
EMBEDS = []; LOOKS = []; real_embed, real_write = CA_._embed_pending_chunks, CA_.archive_turns
def embed_spy(texts, *x, **k): t0 = time.time(); r = real_embed(texts, *x, **k); EMBEDS.append([len(texts), round(time.time() - t0, 2)]); return r
def write_spy(*x, **k): t0 = time.time(); r = real_write(*x, **k); LOOKS.append(round(time.time() - t0, 2)); return r
CA_._embed_pending_chunks = embed_spy; CA_.archive_turns = write_spy
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")); threading.Thread(target=server.run, daemon=True).start()
while not server.started: time.sleep(0.5)

def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; s["repetition_penalty"] = c.get("repetition_penalty") or 1.0
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(a.repo, bool(a.effort))

def ask(body, limit):
    """One request as the app sends it -> (text after the last tool call, all text, thought, counts, finish, error, cut by time)."""
    r = dict(final="", text="", thought=0, calls=[], compactions=0, truncations=0, finish=None, err="", timeout=False, usage=None, kinds={}); t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x", "X-Unsloth-Events": "1"})
    try:
        with urllib.request.urlopen(req, timeout=limit + 60) as res:
            for line in res:
                if time.time() - t0 > limit: r["timeout"] = True; break
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                e = json.loads(line[6:]); kind = e.get("type") or next((k for k in ("context_truncated", "error", "usage") if e.get(k)), "")
                if kind: r["kinds"][str(kind)[:40]] = r["kinds"].get(str(kind)[:40], 0) + 1
                if e.get("type") == "tool_start": r["final"] = ""; r["calls"].append([e.get("tool_name"), e.get("arguments")])
                if isinstance(e.get("context_truncated"), dict): r["truncations"] += 1; r["compactions"] += bool(e["context_truncated"].get("checkpoint_started"))
                if e.get("usage"): r["usage"] = {k: e["usage"].get(k) for k in ("prompt_tokens", "completion_tokens")}
                if e.get("error"): r["err"] = json.dumps(e["error"])[:300]
                for c in e.get("choices") or []:
                    d = c.get("delta") or {}; r["final"] += d.get("content") or ""; r["text"] += d.get("content") or ""; r["thought"] += len(d.get("reasoning_content") or ""); r["finish"] = c.get("finish_reason") or r["finish"]
    except urllib.error.HTTPError as e: r["err"] = f"HTTP {e.code} " + e.read().decode("utf-8", "replace")[:300]
    except Exception as e: r["err"] = f"{type(e).__name__}: {str(e)[:300]}"
    r["secs"] = round(time.time() - t0, 1); return r

out = open(a.out, "a", encoding="utf-8"); loaded = None
for cell in a.cells.split(","):          # NAME@WINDOW:FROM-TO
    name, rest = cell.split("@"); ctx, span = rest.split(":"); ctx = int(ctx); lo, hi = map(int, span.split("-"))
    if loaded != ctx:
        ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1)); loaded = ctx
        print("LOADED", ok, a.repo, "asked", ctx, "effective", b._effective_context_length, "tools", b.supports_tools, "reasoning", b.supports_reasoning, getattr(b, "reasoning_style", None), "gpu_offload", getattr(b, "_gpu_offload_active", None), flush=True)
        if not ok or not b.supports_tools: raise SystemExit("FATAL: model did not load with tool support")
        if T._loaded_token_counter(b._effective_context_length) is None: raise SystemExit("FATAL: results would be cut by a guess, not measured")
    for n, q in enumerate((memory(a.part, False) and facts() if name == "facts" else memory(a.part, name == "evidence"))[lo:hi]):
        if time.time() - START > a.budget_min * 60: print("BUDGET reached, stopping", flush=True); os._exit(0)
        PAGES.clear(); PAGES.update(q["pages"]); SENT.clear(); REPLIES.clear(); EMBEDS.clear(); LOOKS.clear(); tid = f"{name}-{ctx}-{a.seed}-{q['id']}"
        msgs = [*q["history"], {"role": "user", "content": q["ask"]}]
        studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
        for i, m in enumerate(msgs): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": i + 2})
        body = dict(model=a.repo, messages=msgs, stream=True, stream_options={"include_usage": True}, context_overflow="truncate_oldest", **SAMPLE, seed=a.seed, thread_id=tid, session_id=tid, enable_thinking=bool(a.effort),
                    **({"reasoning_effort": a.effort} if a.effort else {}), permission_mode="off", sandbox_level="low", enable_tools=True, enabled_tools=["web_search"], auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=300)
        r = ask(body, 420 if name == "longbench" else a.limit); s = dict(ok=any(k in r["final"].lower() for k in q["gold"].split("|")), said=r["final"].strip()) if name == "facts" else D.score("longmemeval", q, r["final"]); tok = lambda k: sum(x.get(k) or 0 for x in REPLIES)
        opened = {str((c[1] or {}).get("url") or "").rstrip("/") for c in r["calls"] if isinstance(c[1], dict)} & set(q["pages"])
        rec = dict(arm=a.arm, data=name, ctx=ctx, id=q["id"], kind=q["kind"], seed=a.seed, gold=q["gold"], **s, calls=len(r["calls"]), searches=sum(isinstance(c[1], dict) and bool(c[1].get("query")) and c[0] == "web_search" for c in r["calls"]), names=sorted({str(c[0]) for c in r["calls"]}), opened=len(opened), pages=len(q["pages"]), compactions=r["compactions"], truncations=r["truncations"], requests=len(SENT),
                   prompt_new=tok("prompt_n"), prompt_cached=tok("cache_n"), written=tok("predicted_n"), prompt_ms=round(tok("prompt_ms")), secs=r["secs"], timeout=r["timeout"], finish=r["finish"], err=r["err"], thought=r["thought"], first=SENT[0]["sha"] if SENT else "", kinds=r["kinds"], final=r["final"][-900:])
        rec.update(question=q["question"], evidence=q["evidence"], call_list=r["calls"], prompts=[x["messages"] for x in SENT], truncation_events=r["truncations"], embeds=list(EMBEDS), archive_secs=list(LOOKS), first_prompt=(REPLIES[0].get("prompt_n") or 0) + (REPLIES[0].get("cache_n") or 0) if REPLIES else 0, first_prompt_ms=REPLIES[0].get("prompt_ms") if REPLIES else None)
        rec["shown_first"] = bool(SENT) and min(holds(json.dumps(SENT[0]["messages"], ensure_ascii=False), q["evidence"]), default=0) >= .99
        if name != "evidence":
            try: rec["archive"] = archive(tid, q)
            except Exception as e: rec["archive"] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
        out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
        print("ROW", a.arm, name, ctx, q["id"], "ok" if s["ok"] else "--", repr(str(s["said"])[:60]), "gold", repr(q["gold"][:30]), "calls", rec["calls"], "opened", rec["opened"], "compactions", rec["compactions"], "new", rec["prompt_new"], "cached", rec["prompt_cached"], rec["secs"], "TIME" if r["timeout"] else "", r["finish"], r["err"][:120], flush=True)
        if r["timeout"]:
            for _ in range(60):   # the closed connection stops the run; the next question starts on a free server
                time.sleep(1); k = len(REPLIES)
                time.sleep(1)
                if len(REPLIES) == k and not getattr(server.server_state, "tasks", None): break
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
