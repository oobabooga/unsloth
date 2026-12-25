"""Earlier turns of a compacted chat, asked for in the turn that cuts the prompt and in later turns that fit. Runs the picked public questions against the real Studio server over HTTP (POST /v1/chat/completions, the fields the app sends). Only the network fetch of a page is replaced: the page text comes from the dataset."""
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
    r = dict(auto=0, own=[], trunc={}, first=None, final="", text="", thought=0, calls=[], compactions=0, truncations=0, finish=None, err="", timeout=False, usage=None, kinds={}); t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x", "X-Unsloth-Events": "1"})
    try:
        with urllib.request.urlopen(req, timeout=limit + 60) as res:
            for line in res:
                if time.time() - t0 > limit: r["timeout"] = True; break
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                e = json.loads(line[6:]); kind = e.get("type") or next((k for k in ("context_truncated", "error", "usage") if e.get(k)), "")
                if kind: r["kinds"][str(kind)[:40]] = r["kinds"].get(str(kind)[:40], 0) + 1
                if e.get("type") == "tool_start": r["final"] = ""; auto = str(e.get("tool_call_id") or "").startswith("conv_recall_"); r["auto"] += auto; (None if auto or e.get("tool_name") != "search_conversation" else r["own"].append(json.dumps(e.get("arguments"))[:160])); r["calls"].append([e.get("tool_name"), e.get("arguments")])
                if isinstance(e.get("context_truncated"), dict): r["trunc"].update(e["context_truncated"]);
                if isinstance(e.get("context_truncated"), dict): r["truncations"] += 1; r["compactions"] += bool(e["context_truncated"].get("checkpoint_started"))
                if e.get("usage"): r["usage"] = {k: e["usage"].get(k) for k in ("prompt_tokens", "completion_tokens")}
                if e.get("error"): r["err"] = json.dumps(e["error"])[:300]
                for c in e.get("choices") or []:
                    d = c.get("delta") or {}; r["first"] = r["first"] or (round(time.time() - t0, 2) if d.get("content") or d.get("reasoning_content") else None); r["final"] += d.get("content") or ""; r["text"] += d.get("content") or ""; r["thought"] += len(d.get("reasoning_content") or ""); r["finish"] = c.get("finish_reason") or r["finish"]
    except urllib.error.HTTPError as e: r["err"] = f"HTTP {e.code} " + e.read().decode("utf-8", "replace")[:300]
    except Exception as e: r["err"] = f"{type(e).__name__}: {str(e)[:300]}"
    r["secs"] = round(time.time() - t0, 1); return r


import random; from say import OTHER, CHANGED
# Told beside something else, asked for with its own words. Keys written before the first run.
PASSING = [("By the way, the spare key of the shed is in the blue biscuit tin.", "Where is the spare key of the shed?", "biscuit"), ("My neighbour Ruben feeds the cat while we are away.", "Which neighbour feeds the cat?", "ruben"), ("Before I forget it, the code of the bike lock is 4417.", "What is the code of the bike lock?", "4417"),
           ("I saw doctor Amsel today, she was friendly.", "Which doctor did I see?", "amsel"), ("The new sofa comes on the ninth, I am glad about that.", "When does the new sofa come?", "ninth|9"), ("We called the puppy Nutmeg, the children wanted it.", "What did we call the puppy?", "nutmeg"),
           ("The mechanic wants 640 crowns for the brakes, a lot of money.", "How much does the mechanic want for the brakes?", "640"), ("Our tent leaks at the left seam, so I looked for tape.", "Where does our tent leak?", "left|seam"), ("My cousin Ilka plays the harp at the party.", "Which cousin plays the harp?", "ilka"),
           ("The seminar takes place in room C305, says the mail.", "In which room does the seminar take place?", "c305"), ("I parked the van behind the old cinema this morning.", "Where did I park the van?", "cinema"), ("The film we liked so much was called The Salt Road.", "What was the film called that we liked so much?", "salt road")]
OTHER = [OTHER[x] for x in (2, 3, 4, 6, 8, 10, 11, 12, 14, 15, 18, 20)]; OKEYS = "blue;mirela;chemistry|teach;wrist;vegetarian|pescatarian|vegan|meat;beagle;80|eighty;1931;cello;fridge|refrigerator;2019;october".split(";")   # none of them is also corrected below
CKEYS = "cashew;braga;monday;8:15;cycl|bike|bicycle;twelfth|12;ystad|mill;tenth|10;clementine;450;thursday;tallinn".split(";"); CH = CHANGED[8:16] + CHANGED[:4]   # the first eight are asked for in other words
PLAIN = [("What is 17 times 6?", "102"), ("What is the capital of Norway?", "oslo"), ("How many legs does a spider have?", "eight|8"), ("What is the opposite of hot?", "cold"), ("Which month comes after March?", "april"), ("What colour do blue and yellow make?", "green")]
def ntok(t): return b._count_tokens_text(t) if hasattr(b, "_count_tokens_text") else max(1, len(t) // 4)
def chat(k, size):
    """Turns of LongMemEval chats until the window is full by far, with four statements among the first half: one in passing, one asked for in other words, one that is corrected later."""
    r = random.Random(f"later{k}"); fill = []; n = 0; d = r.choice(ALLQ)["haystack_sessions"]; order = r.sample(range(len(d)), len(d))
    for i in order:
        ses = [dict(role=t["role"], content=t["content"]) for t in d[i] if (t["content"] or "").strip()]; ses = ses[1:] if ses and ses[0]["role"] == "assistant" else ses; ses = ses[:len(ses) // 2 * 2]
        if any(x["role"] != ("user", "assistant")[j % 2] for j, x in enumerate(ses)): continue
        fill += ses; n += sum(len(x["content"]) // 4 for x in ses)
        if n > size * 1.35: break
    told = [PASSING[k][0], OTHER[k][0], CH[k][0], CH[k][1]]; pairs = len(fill) // 2; at = sorted(r.sample(range(0, max(4, pairs * 6 // 10)), 4)); spots = dict(zip(at, [told[2], told[0], told[1], told[3]])); out = []
    for p in range(pairs):
        if p in spots: out += [dict(role="user", content=spots[p]), dict(role="assistant", content="Noted.")]
        out += fill[2 * p:2 * p + 2]
    qs = [("passing", PASSING[k][1], PASSING[k][2]), ("other words", OTHER[k][1], OKEYS[k]), ("correction, other words" if k < 8 else "correction, same words", CH[k][2], CKEYS[k]), ("no memory", *PLAIN[k % 6])]; need = {"passing": [told[0]], "other words": [told[1]], "no memory": []}; r.shuffle(qs); return out, qs, need, told[2:]
D.load("longmemeval", "A"); ALLQ = json.load(open(D._get("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json"), encoding="utf-8")); out = open(a.out, "a", encoding="utf-8")
def save(tid, i, role, text, meta=None): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": role, "content": [{"type": "text", "text": text}], "createdAt": i + 2, "parentId": f"{tid}-{i - 1}" if i else None, **({"metadata": {"custom": {"contextTruncation": meta}}} if meta else {})})
def new(tid, hist):
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
    for i, m in enumerate(hist): save(tid, i, m["role"], m["content"])
def turn(tid, hist, q):
    save(tid, len(hist), "user", q); hist.append(dict(role="user", content=q)); SENT.clear(); REPLIES.clear()
    r = ask(dict(model=a.repo, messages=hist, stream=True, stream_options={"include_usage": True}, context_overflow="truncate_oldest", **SAMPLE, seed=a.seed, thread_id=tid, session_id=tid, enable_thinking=False, permission_mode="off", sandbox_level="low", enable_tools=True, enabled_tools=["web_search"], auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=300), a.limit)
    said = r["final"].strip() or "(no answer)"; hist.append(dict(role="assistant", content=said)); save(tid, len(hist) - 1, "assistant", said, r["trunc"] or None); return r
for ctx in map(int, a.cells.split(",")):
    ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, a.repo, ctx, b._effective_context_length, "tools", b.supports_tools, flush=True); assert ok and b.supports_tools
    for k in range(12):
        if time.time() - START > a.budget_min * 60: print("BUDGET reached at", ctx, k, flush=True); os._exit(0)
        base, qs, need, both = chat(k, ctx); where = lambda key, text: any(re.search(rf"(?<![0-9]){re.escape(x)}(?![0-9])" if x[-1:].isdigit() else rf"\b{re.escape(x)}", text.lower()) for x in key.split("|") if x)
        def row(when, kind, q, key, r, n):
            tok = lambda f: sum(x.get(f) or 0 for x in REPLIES); one = json.dumps(SENT[0]["messages"], ensure_ascii=False) if SENT else ""
            inside = lambda t: json.dumps(t, ensure_ascii=False)[1:-1] in one; want = need.get(kind, both if kind.startswith("correction") else []); rec = dict(shown=[inside(t) for t in want], model=a.repo, ctx=ctx, chat=k, seed=a.seed, when=when, turn=n, kind=kind, q=q, key=key, ok=where(key, r["final"]), auto=r["auto"], own=r["own"], calls=len(r["calls"]), cut=bool(r["trunc"].get("checkpoint_started")), recalled=r["trunc"].get("recalled_chunks"), dropped=r["trunc"].get("dropped_messages"), read=tok("prompt_n"), cached=tok("cache_n"), first=r["first"], secs=r["secs"], err=r["err"], timeout=r["timeout"], final=r["final"][:1500], tail=one[-2500:] if a.trace and k < 3 else ""); out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            print("ROW", ctx, k, when, kind, "ok" if rec["ok"] else "--", "cut", rec["cut"], "auto", rec["auto"], "own", len(rec["own"]), "read", rec["read"], repr(rec["final"][:50]), rec["err"][:80], flush=True)
        for kind, q, key in qs:   # the question itself brings the cut
            if kind == "no memory": continue
            tid = f"cut-{ctx}-{k}-{a.seed}-{kind}"; h = [dict(m) for m in base]; new(tid, h); row("with a cut", kind, q, key, turn(tid, h, q), 0)
        tid = f"later-{ctx}-{k}-{a.seed}"; h = [dict(m) for m in base]; new(tid, h); row("the cut before", "opener", "Name one thing that is yellow. One word.", "", turn(tid, h, "Name one thing that is yellow. One word."), 0)
        for n, (kind, q, key) in enumerate(qs, 1): row("later turn", kind, q, key, turn(tid, h, q), n)
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
