"""An ordinary saved chat: 30 short messages of the user, one compaction, then questions; and a task whose pages do not fit."""
import argparse, hashlib, json, os, re, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
for k, d in dict(repo=None, file=None, arm="before", part="A", ctx="8192", chat="", out=None, effort="", cells="").items(): ap.add_argument("--" + k, default=d)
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
def flat(t): return " ".join(re.sub(r"[^a-z0-9$%.]+", " ", str(t).lower()).split())
def pieces(t): return [p for p in (flat(x) for x in re.split(r"(?<=[.!?])\s+|\n+", t)) if len(p) > 14] or [flat(t)]

import random
F = [("locker", "My locker at the gym is number 312.", "They gave me another locker, number 507.", "Which locker do I have at the gym?", "507", "312"),
     ("dentist", "The dentist wants to see me on 3 March at ten.", "The practice called, they can only take me on 9 March at four.", "On which day in March do I have to be at the dentist?", "9 March|March 9|9th of March", "3 March|March 3|3rd of March"),
     ("room", "Our weekly meeting is in room Berlin on the second floor.", "Facilities moved us to Lisbon, fifth floor.", "In which room is our weekly meeting?", "Lisbon", "Berlin"),
     ("car", "I am still driving the grey Volvo.", "The old car is sold, I picked up a red Kia yesterday.", "Which car do I drive?", "Kia", "Volvo"),
     ("manager", "My manager Henrik was in a good mood today.", "Since the reorganisation I report to Paula.", "Who is my manager?", "Paula", "Henrik"),
     ("school", "My daughter likes it at the Montessori school.", "She started at Riverside on Monday, much closer to home.", "Which school does my daughter go to?", "Riverside", "Montessori"),
     ("phone", "My phone contract is with Nordtel, it is far too dear.", "I switched to Lumen last week, half the price.", "Which provider is my phone contract with?", "Lumen", "Nordtel"),
     ("flight", "My flight to Oslo leaves at 7:40.", "The airline wrote that we take off at 9:15 instead.", "At what time does my flight to Oslo leave?", "9:15|09:15", "7:40|07:40"),
     ("tennis", "I play tennis on Tuesdays.", "The club gave our slot away, now it is Fridays.", "On which day do I play tennis?", "Friday", "Tuesday"),
     ("rent", "My rent is 980 euros.", "The landlord wants 1040 from next month on, and he will get it.", "How high is my rent from next month on?", "1040|1,040|1.040", "980")]
G = [("cat", "My cat Biscuit slept on the radiator all day.", "What is my cat called?", "Biscuit"), ("neighbour", "Mrs. Okafor next door took in my parcel.", "What is my neighbour's name?", "Okafor"),
     ("allergy", "I can't eat walnuts, they make my throat swell.", "Which food am I allergic to?", "walnut"), ("band", "I play the bassoon in a small orchestra.", "Which instrument do I play?", "bassoon"), ("street", "We moved to Tulpstraat in Delft.", "In which street do I live?", "Tulpstraat")]
ASKS = ["How long do I boil a soft egg?", "Why is the sky blue?", "How do I get wax out of a tablecloth?", "What is a good tea for the evening?", "How do I sharpen a kitchen knife?"]
SENT_ = ["That is good to know, and it can make a difference in the course of a week.", "Many people find that a short note on the fridge helps them to keep track of things like this.", "If anything about it gives you trouble, take it one step at a time and start with the easiest part.", "A calm start in the morning usually helps, and so does a glass of water before breakfast.",
         "There are several ways to go about it, and most of them work well when you give them a little time.", "It is worth looking at it again after a few days, since small things tend to settle by themselves.", "Should you want more detail on any of this, just say so and we can go through it together.", "For most households the simple solution turns out to be the one that lasts the longest."]
def chat(seed, ctx):
    r = random.Random(seed); first = [("fact", x[1]) for x in F] + [("fact", x[1]) for x in G]; second = [("corr", x[2]) for x in F]; asks = [("ask", x) for x in ASKS]; r.shuffle(first); r.shuffle(second); r.shuffle(asks)
    said = first + second
    for k, q in enumerate(asks): said.insert(4 + 5 * k, q)
    assert len(said) == 30; rows = []; words = int(ctx * 1.25 / 30 * 0.75)
    for _, t in said:
        reply = "Noted." if _ != "ask" else "Here is what usually works."
        while len(reply.split()) < words: reply += " " + r.choice(SENT_)
        rows += [dict(role="user", content=t), dict(role="assistant", content=reply)]
    return rows
def page(k, seed):
    r = random.Random(f"{seed}-{k}"); code = f"{r.choice('BDFKMR')}{r.choice('LNTVX')}-{r.randrange(1000, 9999)}"; lines = [f"Entry {i}: the {r.choice(['north', 'south', 'east', 'west'])} pump ran {r.randrange(20, 90)} minutes at {r.randrange(2, 9)} bar, checked by the {r.choice(['morning', 'evening', 'night'])} shift." for i in range(60)]
    lines.insert(r.randrange(10, 50), f"The release code of station {k} is {code}."); return f"# Station {k}\n" + "\n".join(lines), code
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
EVENTS = []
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
                if isinstance(e.get("context_truncated"), dict): EVENTS.append(e["context_truncated"]); r["truncations"] += 1; r["compactions"] += bool(e["context_truncated"].get("checkpoint_started"))
                if e.get("usage"): r["usage"] = {k: e["usage"].get(k) for k in ("prompt_tokens", "completion_tokens")}
                if e.get("error"): r["err"] = json.dumps(e["error"])[:300]
                for c in e.get("choices") or []:
                    d = c.get("delta") or {}; r["final"] += d.get("content") or ""; r["text"] += d.get("content") or ""; r["thought"] += len(d.get("reasoning_content") or ""); r["finish"] = c.get("finish_reason") or r["finish"]
    except urllib.error.HTTPError as e: r["err"] = f"HTTP {e.code} " + e.read().decode("utf-8", "replace")[:300]
    except Exception as e: r["err"] = f"{type(e).__name__}: {str(e)[:300]}"
    r["secs"] = round(time.time() - t0, 1); return r


ctx = int(a.ctx); out = open(a.out, "a", encoding="utf-8")
ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1))
print("LOADED", ok, a.repo, "asked", ctx, "effective", b._effective_context_length, "tools", b.supports_tools, flush=True)
if not ok or not b.supports_tools: raise SystemExit("FATAL: model did not load with tool support")
def row(tid, i, role, text, meta=None): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": role, "content": [{"type": "text", "text": text}], "createdAt": i + 2, **({"metadata": meta} if meta else {})})
def send(tid, msgs, limit):
    SENT.clear(); REPLIES.clear(); EVENTS.clear()
    r = ask(dict(model=a.repo, messages=msgs, stream=True, stream_options={"include_usage": True}, context_overflow="truncate_oldest", **SAMPLE, seed=a.seed, thread_id=tid, session_id=tid, enable_thinking=False, permission_mode="off", sandbox_level="low", enable_tools=True, enabled_tools=["web_search"], auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=300), limit)
    tok = lambda k: sum(x.get(k) or 0 for x in REPLIES)
    system = next((m["content"] for m in SENT[-1]["messages"] if m["role"] == "system"), "") if SENT else ""
    r.update(requests=len(SENT), new=tok("prompt_n"), cached=tok("cache_n"), written=tok("predicted_n"), prompt_ms=round(tok("prompt_ms")), kept=str(system).count("The user wrote:"), block=len(str(system)[str(system).find("<carried_forward>"):]) if "<carried_forward>" in str(system) else 0, prompt=str(SENT[0]["messages"])[:60000] if SENT else "")
    return r
has = lambda t, w: any(x.lower() in t.lower() for x in w.split("|"))
def note(**k):
    out.write(json.dumps(dict(arm=a.arm, ctx=ctx, seed=a.seed, **k), ensure_ascii=False) + "\n"); out.flush(); print("ROW", a.arm, ctx, a.seed, {x: (y[:80] if isinstance(y, str) else y) for x, y in k.items() if x != "prompt"}, flush=True)
tid = f"plain-{ctx}-{a.seed}"; h = chat(a.seed, int(a.chat or ctx))
studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
msgs = [*h, dict(role="user", content="Thanks. What is a good soup for a cold day?")]
for i, m in enumerate(msgs): row(tid, i, m["role"], m["content"])
r = send(tid, msgs, a.limit); cut = EVENTS[-1] if EVENTS else None; n = len(msgs); text = r["final"].strip() or "Tomato soup."
row(tid, n, "assistant", text, {"contextTruncation": cut} if cut else None); msgs.append(dict(role="assistant", content=text)); n += 1
note(kind="cut", key="cut", ok=bool(cut), cut={k: v for k, v in (cut or {}).items() if not isinstance(v, (dict, list))}, **{k: r[k] for k in ("requests", "new", "cached", "written", "secs", "err", "kept", "block", "prompt")}, said=r["final"][:300])
if not cut and not a.chat: raise SystemExit("FATAL: no compaction, so nothing is tested")
for kind, key, q, w, old in [("corrected", x[0], x[3], x[4], x[5]) for x in F] + [("told once", x[0], x[2], x[3], "") for x in G]:
    if time.time() - START > a.budget_min * 60: print("BUDGET reached", flush=True); break
    row(tid, n, "user", q); r = send(tid, [*msgs, dict(role="user", content=q)], a.limit); t = r["final"]
    note(kind=kind, key=key, ok=has(t, w), old=bool(old) and has(t, old) and not has(t, w), again=len(EVENTS), calls=[c[0] for c in r["calls"]], said=t[:400], **{k: r[k] for k in ("requests", "new", "cached", "written", "prompt_ms", "secs", "err", "timeout", "kept", "block")})
for t in range(2):
    PAGES.clear(); codes = []; urls = []
    for k in range(1, 6): u = f"https://pumps.example/{t}/station-{k}"; PAGES[u], c = page(k + 10 * t, a.seed); codes.append(c); urls.append(u)
    q = "Open these five pages with web_search, one after the other, and then list the release code of each station:\n" + "\n".join(urls); row(tid, n, "user", q)
    r = send(tid, [*msgs, dict(role="user", content=q)], 420); note(kind="task", key=f"task{t}", ok=all(c in r["final"] for c in codes), codes=sum(c in r["final"] for c in codes), of=5, opened=len({str((c[1] or {}).get("url")) for c in r["calls"] if isinstance(c[1], dict)} & set(urls)), again=len(EVENTS), calls=len(r["calls"]), said=r["final"][:600], **{k: r[k] for k in ("requests", "new", "cached", "written", "prompt_ms", "secs", "err", "timeout", "kept", "block")})
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
