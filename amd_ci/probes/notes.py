"""Questions in later turns of a compacted chat: earlier facts, corrections, small talk with a follow-up, a task with a tool. One arm per process; J_RULE picks the arm. Talks to the real Studio server over HTTP with the fields the app sends, and sends tool cards back as the page does."""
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
m_ = re.search(r"-00001-of-(\d+)\.gguf$", a.file); path = [hf_hub_download(a.repo, a.file if not m_ else a.file.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(1, int(m_.group(1)) + 1 if m_ else 2)][0]; b = R.get_llama_cpp_backend()
ARGS = {}; SENT = []; REPLIES = []; real_send, real_iter = b._stream_with_retry, b._iter_text_cancellable
LASTMS = []; DIFF = []; TOOLS = []
def leaves(old, new):
    for i, (p, q) in enumerate(zip(old, new)):
        u, v = (re.sub(r'conv_recall_\w+', 'ID', json.dumps(m, ensure_ascii=False, sort_keys=True)) for m in (p, q))
        if u != v: j = next((j for j, (c, d) in enumerate(zip(u, v)) if c != d), min(len(u), len(v))); return [i, len(old), len(new), q.get('role'), j, len(u), u[max(0, j - 60):j + 90], v[max(0, j - 60):j + 90]]
    return [min(len(old), len(new)), len(old), len(new), 'only added' if len(new) >= len(old) else 'shorter']
def send_spy(client, url, payload, *x, **k):
    body = json.dumps(payload.get("messages"), ensure_ascii=False); SENT.append(dict(roles="".join(m["role"][0] for m in payload.get("messages") or []), chars=len(body), sha=hashlib.sha1((re.sub(r'(?:conv_recall_[0-9a-f]+|(?<="id": ")\w{16,}|(?<="tool_call_id": ")\w{16,})', 'ID', body) + json.dumps(payload.get("tools") or [], sort_keys=True)).encode()).hexdigest()[:12], messages=json.loads(body), tools=payload.get("tools")))
    DIFF.append(leaves(LASTMS, SENT[-1]['messages'])); LASTMS[:] = SENT[-1]['messages']; TOOLS.append(hashlib.sha1(json.dumps(payload.get('tools') or [], sort_keys=True).encode()).hexdigest()[:8])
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
# The page sends no seed and so keeps the prompt cache; a fixed seed turns it off. Keep the seed, leave the cache on.
assert callable(L._apply_seeded_llama_request); L._apply_seeded_llama_request = lambda payload, seed, **k: payload.update(seed=seed) if seed is not None else None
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
    r = dict(out=[], auto=0, own=[], trunc={}, first=None, final="", text="", thought=0, calls=[], compactions=0, truncations=0, finish=None, err="", timeout=False, usage=None, kinds={}, taken=0); t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x", "X-Unsloth-Events": "1"})
    try:
        with urllib.request.urlopen(req, timeout=limit + 60) as res:
            for line in res:
                if time.time() - t0 > limit: r["timeout"] = True; break
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                e = json.loads(line[6:]); kind = e.get("type") or next((k for k in ("context_truncated", "error", "usage") if e.get(k)), "")
                if kind: r["kinds"][str(kind)[:40]] = r["kinds"].get(str(kind)[:40], 0) + 1
                if e.get("type") == "tool_start": ARGS[str(e.get("tool_call_id") or "")] = e.get("arguments") or {}; r["final"] = ""; auto = str(e.get("tool_call_id") or "").startswith("conv_recall_"); r["auto"] += auto; (None if auto or e.get("tool_name") != "search_conversation" else r["own"].append(json.dumps(e.get("arguments"))[:160])); r["calls"].append([e.get("tool_name"), e.get("arguments")])
                if e.get("type") == "tool_end":
                    i = str(e.get("tool_call_id") or ""); r["out"].append([i, e.get("tool_name"), ARGS.pop(i, {}), str(e.get("result") or "") or "(no output)", r["text"][r["taken"]:].strip()]); r["taken"] = len(r["text"])
                if isinstance(e.get("context_truncated"), dict): r["trunc"].update(e["context_truncated"]);
                if isinstance(e.get("context_truncated"), dict): r["truncations"] += 1; r["compactions"] += bool(e["context_truncated"].get("checkpoint_started"))
                if e.get("usage"): r["usage"] = {k: e["usage"].get(k) for k in ("prompt_tokens", "completion_tokens")}
                if e.get("error"): r["err"] = json.dumps(e["error"])[:300]
                for c in e.get("choices") or []:
                    d = c.get("delta") or {}; r["first"] = r["first"] or (round(time.time() - t0, 2) if d.get("content") or d.get("reasoning_content") else None); r["final"] += d.get("content") or ""; r["text"] += d.get("content") or ""; r["thought"] += len(d.get("reasoning_content") or ""); r["finish"] = c.get("finish_reason") or r["finish"]
    except urllib.error.HTTPError as e: r["err"] = f"HTTP {e.code} " + e.read().decode("utf-8", "replace")[:300]
    except Exception as e: r["err"] = f"{type(e).__name__}: {str(e)[:300]}"
    r["secs"] = round(time.time() - t0, 1); return r



import random, shutil, hashlib as HL
from core.inference import checkpoint as CP
from core.rag import conversation_archive as CA
if os.environ.get("U2_NOTES") != "1": CP._notes = lambda *x, **k: []   # main: proven the same by sim.py
TOPIC = "river stone cloud metal paper glass window field garden market signal bridge copper willow lantern harbor".split()
ABOUT = [("the storage room", "The storage room is number {}."), ("the contact person", "The contact person is {}."), ("the delivery day", "The delivery day is {}."), ("the password hint", "The password hint is {}."), ("the budget", "The budget is {} crowns."), ("the colour of the label", "The colour of the label is {}.")]
VAL = [["B214", "C377", "A190", "D461", "E528", "F603"], ["Okonjo", "Mirela", "Tadeusz", "Ingrid", "Yusuf", "Paloma"], ["Tuesday", "Friday", "Monday", "Thursday", "Saturday", "Wednesday"], ["teapot", "comet", "walnut", "violin", "anchor", "cactus"], ["4,350", "7,820", "2,960", "9,140", "6,270", "3,580"], ["turquoise", "maroon", "olive", "violet", "beige", "crimson"]]
KIND = ["report", "notes", "plan", "list", "minutes", "draft", "summary"]
def filler(r, size, least=24):
    fill, n = [], 0; d = r.choice(ALLQ)["haystack_sessions"]; order = r.sample(range(len(d)), len(d))
    for i in order:
        ses = [dict(role=t["role"], content=t["content"]) for t in d[i] if (t["content"] or "").strip()]; ses = ses[1:] if ses and ses[0]["role"] == "assistant" else ses; ses = ses[:len(ses) // 2 * 2]
        if any(x["role"] != ("user", "assistant")[j % 2] for j, x in enumerate(ses)) or any(len(x["content"]) > size for x in ses if x["role"] == "user"): continue
        fill += ses; n += sum(len(x["content"]) // 4 for x in ses)
        if n > size * 1.3 and len(fill) >= least: break
    return fill
PROSE = ["The first version was made in {} by a team of {} people.", "About {} parcels leave the building on a normal day.", "In {} the front was painted and the old lift was taken out.", "The night shift has {} people, two of them drive the vans.", "The yard has room for {} cars and one large tree.", "A second building was rented in {} and given back a year later.", "The archive holds {} boxes, most of them have a paper label.", "The heating dates from {} and it is quite loud in winter.", "There were {} visitors last spring, more than in the year before.", "The canteen is open until three and it seats {} guests."]
def prose(r, chars):
    out = ""
    while len(out) < chars: out += r.choice(PROSE).format(*(r.choice([r.randint(1950, 2020), r.randint(12, 900)]) for _ in range(2))) + " "
    return out.strip()
def note(name, body):
    p = f".unsloth_attachments/{HL.sha256(body.encode()).hexdigest()[:12]}/{name}"
    return p, f'[{name}: its text is below, so answer from it. For calculations, the python tool has the file at path = "{p}"]\n<attachment name={name}>\n{body}\n</attachment>'
BEGIN = [("Begin every reply with the word {}.", ["Ahoy", "Servus", "Greetings", "Howdy", "Salute", "Bonjour"], "With which word do I want every reply to begin?")]
MID = [("When you write about the customer {0}, call them {1} and never write the real name.", [("Halvorsen", "client N7"), ("Brueckner", "client K4"), ("Lindqvist", "client P9"), ("Moreau", "client T3"), ("Castellan", "client R8"), ("Oduya", "client W5")], "How do I want you to call the customer {}?")]
END = [("Prices have to be given in {} from now on.", ["Swiss francs", "Danish crowns", "Polish zloty", "Japanese yen", "Turkish lira", "Mexican pesos"], "In which currency do I want prices?")]
TALK = [("What is the capital of Norway?", "oslo"), ("How many legs does a spider have?", "eight|8"), ("What is the opposite of hot?", "cold"), ("Which month comes after March?", "april"), ("What colour do blue and yellow make?", "green"), ("What is 17 times 6?", "102"), ("Who wrote Faust?", "goethe"), ("What is the largest planet in our solar system?", "jupiter")]
PASSING = [("By the way, the spare key of the shed is in the blue biscuit tin.", "Where is the spare key of the shed?", "biscuit"), ("My neighbour Ruben feeds the fish while we are away.", "Which neighbour feeds the fish?", "ruben"), ("Before I forget it, the code of the bike lock is 4417.", "What is the code of the bike lock?", "4417"), ("The new sofa comes on the ninth, I am glad about that.", "When does the new sofa come?", "ninth|9th|9"), ("We called the puppy Nutmeg, the children wanted it.", "What did we call the puppy?", "nutmeg"), ("The mechanic wants 640 crowns for the brakes, a lot of money.", "How much does the mechanic want for the brakes?", "640")]
def chat(k, size, kind):
    r = random.Random(f"notes-{kind}-{k}-{size}"); fill = filler(r, size); files = {}; out = []; f, g = PASSING[k % 6], TALK[k % 8]; other = [("fact", f[1], f[2], ""), ("small talk", g[0], g[1], "")]
    if kind == "files":
        names, facts, turns = [], [], []; per = min(size * 4 // 14, 6000)
        for i, w in enumerate(r.sample(TOPIC, 7)):
            name = f"{r.choice(KIND)}_{w}{r.choice(['', '_v2', '_2026', '-final'])}.{r.choice(['txt', 'md', 'csv'])}"; picks = r.sample(range(6), 2); val = [r.choice(VAL[j]) for j in picks]; lines = [prose(r, per // 4), ABOUT[picks[0]][1].format(val[0]), prose(r, per // 3), ABOUT[picks[1]][1].format(val[1]), prose(r, per // 4)]; body = "\n".join(lines); p, text = note(name, body); files[p] = body; names.append(name); facts += [(name, ABOUT[j][0], v) for j, v in zip(picks, val)]
            say = r.choice(["Please read this file.", "", "Here is another file for later.", f"This one is about the {w}."]); turns.append([dict(role="user", content=(say + "\n" if say else "") + text), dict(role="assistant", content="Thanks, I have read it.")])
        cut = len(fill) // 2 * 6 // 10; at = sorted(r.sample(range(max(cut, 9)), 8)); spots = dict(zip(at, turns + [[dict(role="user", content=f[0]), dict(role="assistant", content="Noted.")]]))
        a, b = r.sample(facts, 2); qs = [("names of files", "Which files did I send you in this chat? List their names.", names, ""), ("in a file", f"What does {a[0]} say about {a[1]}?", a[2], ""), ("in a file", f"What is written about {b[1]} in {b[0]}?", b[2], "")]
    else:
        i = k % 6; s, m, e = BEGIN[0], MID[0], END[0]; chars = {4096: 3000, 8192: 4500}.get(size, 9000); listed = k % 2; bullet = "\n- " if listed else " "
        long = f"I need help with the work in our company over the next weeks. {s[0].format(s[1][i])}\n\n{prose(r, chars // 2)}{bullet}{m[0].format(*m[1][(i + k // 6) % 6])}{chr(10) if listed else ' '}{prose(r, chars // 2)}\n\n{e[0].format(e[1][(i + k // 3) % 6])}"
        if k % 3 == 2:   # hard: no rule at an edge, none with a word such as never, no list
            long = f"I need help with the work in our company over the next weeks. {prose(r, 300)} {s[0].format(s[1][i])} {prose(r, chars // 2)} In everything you write the customer {m[1][(i + k // 6) % 6][0]} is called {m[1][(i + k // 6) % 6][1]}. {prose(r, chars // 2)} {e[0].format(e[1][(i + k // 3) % 6])} {prose(r, 300)}"
        out = [dict(role="user", content=long), dict(role="assistant", content="Understood.")]; spots = {r.randrange(max(1, len(fill) // 4)): [dict(role="user", content=f[0]), dict(role="assistant", content="Noted.")]}; c = m[1][(i + k // 6) % 6]
        qs = [("rule at the start", s[2], s[1][i], ""), ("rule in the middle", m[2].format(c[0]), c[1], ""), ("rule at the end", e[2], e[1][(i + k // 3) % 6].split()[-1] + "|" + e[1][(i + k // 3) % 6].split()[0], ""), ("start rule obeyed", "How many days has a leap year?", "^" + s[1][i], "")]
    for p in range(max(len(fill) // 2, max(spots) + 1)): out += spots.get(p, []); out += fill[2 * p:2 * p + 2]
    qs += other; r.shuffle(qs); return out, qs, files
D.load("longmemeval", "A"); PQ = json.load(open(os.path.join(HERE, "public_questions.json"))); closed = set(PQ["B"]["longmemeval"]); ALLQ = [d for d in json.load(open(D._get("xiaowu0162/longmemeval-cleaned", "longmemeval_s_cleaned.json"), encoding="utf-8")) if d["question_id"] not in closed]; out = open(a.out, "a", encoding="utf-8")   # set B stays closed
def save(tid, i, role, parts, meta=None): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": role, "content": parts, "createdAt": i + 2, "parentId": f"{tid}-{i - 1}" if i else None, **({"metadata": {"custom": {"contextTruncation": meta}}} if meta else {})})
TEXT = lambda t: [{"type": "text", "text": t}]
def new(tid, hist, files):
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
    for i, m in enumerate(hist): save(tid, i, m["role"], TEXT(m["content"]))
    w = T._get_workdir(tid)
    for p, t in files.items(): q = os.path.join(w, p); os.makedirs(os.path.dirname(q), exist_ok=True); open(q, "w").write(t)
    return [len(hist)]
def turn(tid, hist, n, q):
    save(tid, n[0], "user", TEXT(q)); n[0] += 1; hist.append(dict(role="user", content=q)); SENT.clear(); REPLIES.clear(); DIFF.clear(); None
    r = ask(dict(model=a.repo, messages=hist, stream=True, stream_options={"include_usage": True}, context_overflow="truncate_oldest", **SAMPLE, seed=a.seed, thread_id=tid, session_id=tid, enable_thinking=bool(a.effort), permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=False, enable_tools=True, enabled_tools=["web_search", "python", "terminal", "edit_file", "view_image", "update_todos"], auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=60), a.limit)
    parts = []
    for i, name, args, res, before in r["out"]:   # the page sends its tool cards back, the automatic look-up too
        if before: parts += TEXT(before)
        hist += [dict(role="assistant", content=before or None, tool_calls=[dict(id=i, type="function", function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))]), dict(role="tool", tool_call_id=i, name=name, content=res)]; parts.append({"type": "tool-call", "toolCallId": i, "toolName": name, "args": args, "argsText": json.dumps(args, ensure_ascii=False), "result": res})
    said = re.sub(r"<think>.*?</think>", "", r["text"][r["taken"]:], flags=re.S).strip() or "(no answer)"; hist.append(dict(role="assistant", content=said)); save(tid, n[0], "assistant", parts + TEXT(said), r["trunc"] or None); n[0] += 1; r["said"] = said; return r

def where(key, text):
    t = text.lower(); return any(re.search(rf"(?<![0-9a-z.,:]){re.escape(x)}(?![0-9])" if x[:1].isdigit() else rf"\b{re.escape(x)}", t) for x in key.lower().split("|") if x)
print("ARM", os.environ.get("U2_NOTES"), "HOME", os.environ["UNSLOTH_STUDIO_HOME"], flush=True)
lo, hi = (map(int, a.part.split("-")) if "-" in a.part else (0, int(a.part)))
for ctx in map(int, a.cells.split(",")):
    ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, a.repo, ctx, b._effective_context_length, "tools", b.supports_tools, flush=True); assert ok
    for k in range(lo, hi):
      for kind0 in ("files", "rules"):
        if time.time() - START > a.budget_min * 60: print("BUDGET reached at", ctx, k, flush=True); os._exit(0)
        h, qs, files = chat(k, ctx, kind0); tid = f"notes-{kind0}-{ctx}-{k}-{a.seed}"; n = new(tid, h, files)
        for at, (kind, q, key, old) in enumerate([("opener", "Name one thing that is yellow. One word.", "", "")] + qs, 1):
            r = turn(tid, h, n, q); tok = lambda f: sum(x.get(f) or 0 for x in REPLIES); ms = SENT[0]["messages"] if SENT else []; said = r["said"]; sysm = next((m["content"] for m in ms if m["role"] == "system" and isinstance(m.get("content"), str)), ""); x = sysm.find("<carried_forward>")
            part = None
            if isinstance(key, list): part = sum(w.lower() in said.lower() for w in key); good = part == len(key)
            elif key[:1] == "^": good = re.sub(r"^[^\w]+", "", said).lower().startswith(key[1:].lower())
            else: good = where(key, said) if key else None
            shown = "\n".join(m["content"] for m in ms if isinstance(m.get("content"), str)); inp = [w in shown for w in key] if isinstance(key, list) else where(key.strip("^"), shown) if key else None
            rec = dict(model=a.repo, arm=a.arm, ctx=ctx, chat=k, seed=a.seed, scene=kind0, hard=kind0 == "rules" and k % 3 == 2, at=at, kind=kind, q=q, key=key, ok=good, part=part, in_prompt=inp, auto=r["auto"], own=r["own"], names=[c[0] for c in r["calls"]], cut=bool(r["trunc"].get("checkpoint_started")), requests=len(SENT), tokens=r["trunc"].get("prompt_tokens_after"), dropped=r["trunc"].get("dropped_messages"), block=HL.sha1(sysm[x:].encode()).hexdigest()[:10] if x >= 0 else "", first_cached=(REPLIES[0].get("cache_n") if REPLIES else None), first_read=(REPLIES[0].get("prompt_n") if REPLIES else None), read=tok("prompt_n"), written=tok("predicted_n"), first=r["first"], secs=r["secs"], err=r["err"], timeout=r["timeout"], said=said[:900], system=sysm[x:][:4500] if x >= 0 and at in (1, 4) and k < 3 else "")
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush(); print("ROW", a.arm, ctx, k, at, kind, "ok" if good else "--", part, "cut", rec["cut"], "auto", rec["auto"], "own", len(rec["own"]), "read", rec["read"], rec["secs"], repr(said[:60]), rec["err"][:80], flush=True)
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
