"""Questions in later turns of a compacted chat: earlier facts, corrections, small talk with a follow-up, a task with a tool. One arm per process; J_RULE picks the arm. Talks to the real Studio server over HTTP with the fields the app sends, and sends tool cards back as the page does."""
import argparse, hashlib, json, os, re, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
for k, d in dict(repo=None, file=None, arm="before", part="A", out=None, effort="", cells="", mode="all").items(): ap.add_argument("--" + k, default=d)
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
from core.rag import conversation_archive as CAX
print("TREE", L.__file__, flush=True)
assert os.path.realpath(L.__file__).startswith(os.path.realpath(os.environ["STUDIO_BACKEND"])), "wrong tree"
app = studio_main.app
for f in (auth.get_current_subject, auth.get_current_subject_allow_password_change): app.dependency_overrides[f] = lambda: "unsloth"
PAGES = {}
T._download_page = lambda url, *x, **k: ("text", url, PAGES[url.rstrip("/")]) if url.rstrip("/") in PAGES else "Failed to fetch URL: HTTP 404"
T._ddgs_text = lambda *x, **k: []   # no live web: an open search finds nothing
assert callable(T._wikipedia_search); T._wikipedia_search = lambda *x, **k: []   # nor does its fallback
path = hf_hub_download(a.repo, a.file); b = R.get_llama_cpp_backend()
PAGE_TOOLS = ["web_search", "python", "terminal", "edit_file", "view_image", "update_todos"]   # what the page sends with web search and code on
SHADOW = []; real_recall = L._archive_and_recall; ARM = os.environ.get("J_RULE", "0")
def _parts(text): return re.findall(r"<chunk\b[^>]*>.*?</chunk>", text, flags=re.S)
def _user_only(text): return re.sub(r"(<chunk\b[^>]*>\n?user: .*?)\nassistant: .*?(\n?</chunk>)", r"\1\2", text, flags=re.S)
def _sentences(q, around):
    words = [CAX._singular(w) for w in CAX.store.words(q) if w not in CAX.store._ARCHIVE_STOPWORDS]
    def cut(m):
        head, body, tail = m[1], m[2], m[3]; out = []
        for who in re.split(r"\n(?=(?:user|assistant): )", body.strip("\n")):
            label = re.match(r"(?:user|assistant): ", who); label = label[0] if label else ""; ss = re.split(r"(?<=[.!?])\s+|\n+", who[len(label):]); hit = {i for i, h in enumerate(CAX._words_held(words, ss[:]).keys())} if False else set(CAX._words_held(words, ss)); keep = sorted({j for i in hit for j in range(i - around, i + around + 1) if 0 <= j < len(ss)})
            if keep: out.append(label + " ".join(ss[j] for j in keep))
        return head + "\n" + "\n".join(out or [body.strip("\n")]) + "\n" + tail
    return lambda text: re.sub(r"(<chunk\b[^>]*>)(.*?)(</chunk>)", cut, text, flags=re.S)
def recall_spy(conversation, before, **k):
    if os.environ.get("J_SHADOW") != "1":
        if ARM == "0": k["first_step"] = False
        return real_recall(conversation, before, **k)
    if k.get("first_step") and not k.get("force_recall"):
        row = dict(budget=k.get("recall_budget_tokens"), most=k.get("recall_most_tokens"), done=bool(k.get("recall_done")), window=b._effective_context_length)
        try:
            asked = k.get("query_messages") or k.get("branch_messages") or conversation; q = T._last_user_text(asked); count = k["count_tokens"]; row.update(q=q[:80], yes=bool(L._is_unanswered(conversation) and L._matches_a_later_question(k["thread_id"], asked, k.get("branch_messages"))))
            row["prompt"] = count(conversation)
            last = max((i for i, m in enumerate(conversation) if m.get("role") == "user"), default=0); card = lambda c: str((c or {}).get("id") or "").startswith("conv_recall_")
            bare = [m for i, m in enumerate(conversation) if i >= last or not (str(m.get("tool_call_id") or "").startswith("conv_recall_") or (m.get("tool_calls") and all(card(c) for c in m["tool_calls"])))]
            row["cards"] = row["prompt"] - count(bare) if len(bare) < len(conversation) else 0; row["behind_card"] = count(conversation[next((i for i, m in enumerate(conversation) if str(m.get("tool_call_id") or "").startswith("conv_recall_")), len(conversation) - 1):])
            if row["yes"]:
                for n in (4, 3, 2):
                    r = T.build_conversation_recall(conversation, k["thread_id"], style="tool", top_k=n, branch_messages=k.get("branch_messages"), query_messages=k.get("query_messages"))
                    if not r: continue
                    row[f"got{n}"] = r.get("sources")
                    for name, f in (("whole", lambda t: t), ("user", _user_only), ("near1", _sentences(q, 1)), ("near0", _sentences(q, 0))):
                        ms = json.loads(json.dumps(r["messages"])); ms[-1]["content"] = f(ms[-1]["content"]); row[f"{name}{n}"] = count([*conversation, *ms]) - row["prompt"]; row[f"text_{name}{n}"] = ms[-1]["content"][:3000]
        except Exception as e: row["error"] = repr(e)[:300]
        SHADOW.append(row)
        if ARM == "0": k["first_step"] = False
    return real_recall(conversation, before, **k)
L._archive_and_recall = recall_spy
WAITS = []; real_exec = T.execute_tool
def timed_exec(name, *x, **k):
    t = time.time()
    try: return real_exec(name, *x, **k)
    finally: WAITS.append((str(name), t, time.time()))
T.execute_tool = timed_exec
def waited(names):
    total, end = 0.0, 0.0
    for _, u, v in sorted((w for w in WAITS if w[0] in names), key=lambda w: w[1]): total += max(0.0, v - max(u, end)); end = max(end, v)
    return round(total, 2)
ARGS = {}; SENT = []; REPLIES = []; real_send, real_iter = b._stream_with_retry, b._iter_text_cancellable
LASTMS = []; DIFF = []; TOOLS = []
def leaves(old, new):
    for i, (p, q) in enumerate(zip(old, new)):
        u, v = (re.sub(r'conv_recall_\w+', 'ID', json.dumps(m, ensure_ascii=False, sort_keys=True)) for m in (p, q))
        if u != v: j = next((j for j, (c, d) in enumerate(zip(u, v)) if c != d), min(len(u), len(v))); return [i, len(old), len(new), q.get('role'), j, len(u), u[max(0, j - 60):j + 90], v[max(0, j - 60):j + 90]]
    return [min(len(old), len(new)), len(old), len(new), 'only added' if len(new) >= len(old) else 'shorter']
def send_spy(client, url, payload, *x, **k):
    stamp('send'); body = json.dumps(payload.get("messages"), ensure_ascii=False); SENT.append(dict(roles="".join(m["role"][0] for m in payload.get("messages") or []), chars=len(body), sha=hashlib.sha1((re.sub(r'(?:conv_recall_[0-9a-f]+|(?<="id": ")\w{16,}|(?<="tool_call_id": ")\w{16,})', 'ID', body) + json.dumps(payload.get("tools") or [], sort_keys=True)).encode()).hexdigest()[:12], messages=json.loads(body), tools=payload.get("tools")))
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

TIM = {}; T0 = [0.0]
def clock(owner, name, label=None):
    if not hasattr(owner, name): return
    f = getattr(owner, name); label = label or name
    def w(*x, **k):
        t = time.perf_counter()
        try: return f(*x, **k)
        finally: q = TIM.setdefault(label, [0, 0.0]); q[0] += 1; q[1] += time.perf_counter() - t
    setattr(owner, name, w)
def stamp(label): TIM.setdefault(label, [1, round(time.time() - T0[0], 4)])
from storage import studio_db as SDB
for n in ("_compaction_branch_states", "_sticky_compaction_details", "_fit_context", "_can_reset_epoch", "_memory_tool_withheld", "_open_live_tool_turn", "_splice_live_tool_turns", "_matches_a_later_question", "_sticky_recall_state", "_archive_and_recall", "_conversation_recall_reserve"): clock(L, n)
for n in ("archive_turns", "_transcript_positions", "_active_chain", "branch_message_texts", "_as_wire", "can_archive", "note_branch", "holds_an_answer"): clock(CAX, n, "CA." + n)
for n in ("list_chat_messages", "chat_thread_has_context_truncation"): clock(SDB, n, "db." + n)
clock(b, "_count_prompt")
try:
    from core.inference import earlier_recalls as ER; clock(ER, "branch_states", "ER.branch_states"); clock(ER, "without_later_recalls", "ER.without_later")
except ImportError: pass
real_gen = b.generate_chat_completion_with_tools
def gen_spy(*x, **k): stamp("enter"); yield from real_gen(*x, **k)
b.generate_chat_completion_with_tools = gen_spy
# The page sends no seed and so keeps the prompt cache; a fixed seed turns it off. Keep the seed, leave the cache on.
assert callable(L._apply_seeded_llama_request); L._apply_seeded_llama_request = lambda payload, seed, **k: payload.update(seed=seed) if seed is not None else None
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")); threading.Thread(target=server.run, daemon=True).start()
while not server.started: time.sleep(0.5)
def real_token():   # a request of several MB is checked before the overrides above apply
    import sqlite3
    from auth import storage as AS
    AS.ensure_default_admin(); name = AS.DEFAULT_ADMIN_USERNAME
    with AS.get_connection() as c: c.execute("UPDATE auth_user SET must_change_password=0"); c.commit()
    return auth.create_access_token(name)
TOKEN = real_token()

def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; s["repetition_penalty"] = c.get("repetition_penalty") or 1.0
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(a.repo, bool(a.effort))

def ask(body, limit):
    """One request as the app sends it -> (text after the last tool call, all text, thought, counts, finish, error, cut by time)."""
    r = dict(out=[], think="", gaps=[], last=time.time(), auto=0, own=[], trunc={}, first=None, final="", text="", thought=0, calls=[], compactions=0, truncations=0, finish=None, err="", timeout=False, usage=None, kinds={}, taken=0); t0 = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + TOKEN, "X-Unsloth-Events": "1"})
    try:
        with urllib.request.urlopen(req, timeout=limit + 60) as res:
            for line in res:
                if time.time() - t0 > limit: r["timeout"] = True; break
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                e = json.loads(line[6:]); now = time.time(); (r["gaps"].append([round(now - t0, 1), round(now - r["last"], 1), str(e.get("type") or list(e)[:3])[:60]]) if now - r["last"] > 3 else None); r["last"] = now; kind = e.get("type") or next((k for k in ("context_truncated", "error", "usage") if e.get(k)), "")
                if kind: r["kinds"][str(kind)[:40]] = r["kinds"].get(str(kind)[:40], 0) + 1
                if e.get("type") == "tool_start": ARGS[str(e.get("tool_call_id") or "")] = e.get("arguments") or {}; r["final"] = ""; auto = str(e.get("tool_call_id") or "").startswith("conv_recall_"); r["auto"] += auto; (None if auto or e.get("tool_name") != "search_conversation" else r["own"].append(json.dumps(e.get("arguments"))[:160])); r["calls"].append([e.get("tool_name"), e.get("arguments")])
                if e.get("type") == "tool_end":
                    i = str(e.get("tool_call_id") or ""); r["out"].append([i, e.get("tool_name"), ARGS.pop(i, {}), str(e.get("result") or "") or "(no output)", r["text"][r["taken"]:].strip(), r["think"]]); r["taken"] = len(r["text"]); r["think"] = ""
                if isinstance(e.get("context_truncated"), dict): r["trunc"].update(e["context_truncated"]);
                if isinstance(e.get("context_truncated"), dict): r["truncations"] += 1; r["compactions"] += bool(e["context_truncated"].get("checkpoint_started"))
                if e.get("usage"): r["usage"] = {k: e["usage"].get(k) for k in ("prompt_tokens", "completion_tokens")}
                if e.get("error"): r["err"] = json.dumps(e["error"])[:300]
                for c in e.get("choices") or []:
                    d = c.get("delta") or {}; r["first"] = r["first"] or (round(time.time() - t0, 2) if d.get("content") or d.get("reasoning_content") else None); r["final"] += d.get("content") or ""; r["text"] += d.get("content") or ""; r["thought"] += len(d.get("reasoning_content") or ""); r["think"] += d.get("reasoning_content") or ""; r["finish"] = c.get("finish_reason") or r["finish"]
    except urllib.error.HTTPError as e: r["err"] = f"HTTP {e.code} " + e.read().decode("utf-8", "replace")[:300]
    except Exception as e: r["err"] = f"{type(e).__name__}: {str(e)[:300]}"
    r["secs"] = round(time.time() - t0, 2); return r



import random, shutil; from say import OTHER, SAME, CHANGED
from core.rag import conversation_archive as CA
OLD = "marigold;300;tuesday|9;lisbon;4|four;8080;dove|14;biscuit;walnut;porto;friday|nine|9;6:40;tram|12;fifth|5th|5;lund|barn;third|3rd|3".split(";")
NEW = "clementine;450;thursday|11;tallinn;11|eleven;9443;heron|62;pepper;cashew;braga;monday;8:15;cycl|bike|bicycle;twelfth|12th|12;ystad|mill;tenth|10th|10".split(";")
PASSING = [("By the way, the spare key of the shed is in the blue biscuit tin.", "Where is the spare key of the shed?", "biscuit"), ("My neighbour Ruben feeds the fish while we are away.", "Which neighbour feeds the fish?", "ruben"), ("Before I forget it, the code of the bike lock is 4417.", "What is the code of the bike lock?", "4417"),
           ("I saw doctor Amsel today, she was friendly.", "Which doctor did I see?", "amsel"), ("The new sofa comes on the ninth, I am glad about that.", "When does the new sofa come?", "ninth|9th|9"), ("We called the puppy Nutmeg, the children wanted it.", "What did we call the puppy?", "nutmeg"),
           ("The mechanic wants 640 crowns for the brakes, a lot of money.", "How much does the mechanic want for the brakes?", "640"), ("Our tent leaks at the left seam, so I looked for tape.", "Where does our tent leak?", "left|seam"), ("My cousin Ilka plays the harp at the party.", "Which cousin plays the harp?", "ilka"),
           ("The seminar takes place in room C305, says the mail.", "In which room does the seminar take place?", "c305"), ("I parked the van behind the old cinema this morning.", "Where did I park the van?", "cinema"), ("The film we liked so much was called The Salt Road.", "What was the film called that we liked so much?", "salt road")]
FS = PASSING + [(*SAME[i], g) for i, g in ((6, "heron-62-slate"), (7, "4471"), (9, "june"), (10, "350"), (11, "okonjo"), (12, "b214"), (14, "7702"), (15, "2028"))]
GO = {2: "blue", 3: "mirela", 4: "chemistry|teach", 6: "wrist", 8: "vegetarian|pescatarian|vegan|meat", 10: "beagle", 11: "80|eighty", 12: "1931", 14: "cello", 15: "fridge|refrigerator", 16: "height", 17: "screen", 18: "2019", 20: "october", 21: "jansson", 22: "hail", 23: "three weeks|3 weeks", 25: "bakery", 26: "harbour|harbor", 27: "allerg", 29: "neighbour|neighbor", 32: "finnish", 33: "cold", 34: "green", 35: "3,100|3100|3.100", 36: "salt", 37: "elm|post office", 38: "two goals|2 goals|lost", 39: "armchair"}
FO = [(*OTHER[i], g) for i, g in GO.items()]
TALK = [("What is the capital of Norway?", "oslo", "And the capital of Sweden?", "stockholm"), ("How many legs does a spider have?", "eight|8", "And an ant?", "six|6"), ("What is the opposite of hot?", "cold", "And the opposite of wet?", "dry"), ("Which month comes after March?", "april", "And the one after that?", "may"),
        ("What colour do blue and yellow make?", "green", "And red and yellow?", "orange"), ("What is 17 times 6?", "102", "And half of that?", "51"), ("Who wrote Faust?", "goethe", "In which language did he write it?", "german"), ("What is the largest planet in our solar system?", "jupiter", "And the smallest one?", "mercury"),
        ("What is the chemical symbol for gold?", "au", "And for silver?", "ag"), ("In which country is the Eiffel Tower?", "france", "And in which city there?", "paris"), ("How many minutes are in two hours?", "120", "And how many seconds is that?", "7200|7,200|7.200"), ("How do you say good evening in Spanish?", "buenas", "And good morning?", "buenos")]
def LOG(bad): return "".join(f"2026-12-20 04:0{i}:11 disk {d} step {i} finished without errors\n" for i, d in enumerate(("K118", "K209", "K377", "K441"))) + f"2026-12-20 04:09:40 ALERT disk {bad} is failing\n"
TASK = [({"logs/3.log": LOG("K552")}, "Read the log with the command: cat logs/3.log . Then tell me in one sentence which disk is failing.", "k552"), ({"data/names.txt": "Ana\nBoris\nChen\nDiana\nEmre\nFay\nGoran\n"}, "How many lines does the file data/names.txt have? Use a command.", "7|seven"),
        ({"notes/meeting.txt": "Agenda\n1 New printer\n2 Holidays\nThe minutes are taken by Yusuf.\nEnd at four.\n"}, "Read the file notes/meeting.txt and tell me who takes the minutes.", "yusuf"), ({"app/server.log": "start\nready\nERROR 5813 pool is empty\nstop\n"}, "Find the line with ERROR in app/server.log and tell me the number of the error.", "5813"),
        ({"invoices/a.txt": "x" * 40, "invoices/b.txt": "x" * 900, "invoices/c.txt": "x" * 310}, "Which file in the folder invoices is the largest? Look with a command and answer with its name.", "b.txt"), ({"config/app.ini": "[web]\nhost=local\nport=7431\ndebug=no\n"}, "Which port is set in config/app.ini? Look with a command.", "7431"),
        ({"plan/week.csv": "day,shift\nmon,early\ntue,late\nwed,night\nthu,off\n"}, "Look into plan/week.csv with a command. Which shift stands there for wed?", "night"), ({"stock/list.txt": "lamp 14\nchair 62\nclock 9\n"}, "Read stock/list.txt with a command and tell me how many chairs there are.", "62"),
        ({"in/one.txt": "48\n", "in/two.txt": "57\n"}, "Add the numbers in the files in/one.txt and in/two.txt with a command and tell me the sum.", "105"), ({"README.md": "# Tool\nLicence: MPL-2.0\nWritten by the Aurora group\n"}, "Look into README.md with a command and tell me who wrote the tool.", "aurora"),
        ({"src/main.py": "def add(a, b):\n    return a + b\n\ndef area(w, h):\n    return w * h\n"}, "List the names of the functions in src/main.py. Read the file with cat.", "area"), ({"backup/state.json": "{\"last\": \"2026-11-04\", \"files\": 318}\n"}, "Look into backup/state.json with a command. How many files does it name?", "318")]
import facts2 as F2, facts3 as F3
FS, FO, TALK, TASK = F2.FS, F2.FO, F2.TALK, F2.TASK
def chat(k, size):
    """Turns of LongMemEval chats until the window is full by far. In the first six tenths stand a fact asked for in its own words, one asked for in other words, and two that are corrected later."""
    r = random.Random(f"later-d{a.mode}-{k}-{size}"); fill = []; n = 0; d = r.choice(ALLQ)["haystack_sessions"]; order = r.sample(range(len(d)), len(d))
    for i in order:
        ses = [dict(role=t["role"], content=t["content"]) for t in d[i] if (t["content"] or "").strip()]; ses = ses[1:] if ses and ses[0]["role"] == "assistant" else ses; ses = ses[:len(ses) // 2 * 2]
        if any(x["role"] != ("user", "assistant")[j % 2] for j, x in enumerate(ses)): continue
        fill += ses; n += sum(len(x["content"]) // 4 for x in ses)
        if n > size * 1.5 and len(fill) >= 24: break
    j = k + (({"corr": 46}.get(a.mode, 36)) if size > 4096 else 0); fs, fo, cs, co = FS[(j * 7 + 3) % 24], FO[(j * 11 + j // 24 + 5) % 24], F3.CS[j % 24], F3.CO[(j * 5 + j // 24) % 24]
    pairs = len(fill) // 2; at = sorted(r.sample(range(0, max(6, pairs * 6 // 10)), 6)); first = [cs[0], co[0], fs[0]]; second = [cs[1], co[1], fo[0]]; r.shuffle(first); r.shuffle(second); spots = dict(zip(at, first + second)); out = []
    for p in range(max(pairs, 6)):
        if p in spots: out += [dict(role="user", content=spots[p]), dict(role="assistant", content="Noted.")]
        out += fill[2 * p:2 * p + 2]
    Q = {"fs": ("fact, same words", fs[1], fs[2], "", [fs[0]]), "fo": ("fact, other words", fo[1], fo[2], "", [fo[0]]), "cs": ("correction, same words", cs[2], cs[4], cs[3], [cs[1], cs[0]]), "co": ("correction, other words", co[2], co[4], co[3], [co[1], co[0]])}
    if a.mode == "corr": qs = [Q[x] for x in Q]; r.shuffle(qs); files = {}
    elif k % 2 == 0:
        t = TALK[(j // 2) % 12]; two = [Q[x] for x in (("fs", "co") if k % 4 == 0 else ("fo", "cs"))]; r.shuffle(two); pair = [("small talk", t[0], t[1], "", []), ("follow-up", t[2], t[3], "", [])]; put = r.randrange(3); qs = two[:put] + pair + two[put:]; files = {}
    else:
        f, q, g = TASK[(j // 2) % 12]; skip = ("fs", "fo", "cs", "co")[(k // 2) % 4]; qs = [Q[x] for x in Q if x != skip] + [("task with a tool", q, g, "", [])]; r.shuffle(qs); files = f
    return out, qs, files, [x[2] for x in (fs, fo)] + [cs[4], co[4], cs[3], co[3]]
EXTALK = """What is my best option for a small balcony that gets no sun?|Ferns and ivy. Both grow well in the shade and need little care.
Is my wool jumper ruined if it went in at 40 degrees?|Not always. Soak it in cool water with a little hair conditioner, then pull it into shape and dry it flat.
What is a good first bread for my new oven?|A plain white loaf in a tin. It forgives most mistakes.
FACT|Noted.
What is the easiest knot for my hammock?|Two half hitches. They hold well and come undone without a fight.
Is my compost heap too wet?|If water comes out when you squeeze a handful, yes. Mix in torn cardboard.
What is a fair price for my old lamp?|Look at what three like it were sold for, not at what people ask.
What is a nice walk for my mother, who does not like hills?|The path along the canal. It has benches every few hundred metres.
Is my bicycle fine outside in winter?|With a cover and an oiled chain, yes. Wipe the salt off after each ride.
What is the right height for my desk?|Your elbows should rest on it at a right angle, about 72 cm for most people."""
WHO = "Mara Joren Tilda Osric Fenna Wendel Brina Cosmo Hester Ludo".split()
WHAT = "brings two folding tables|paints the sign for the gate|sells cakes from ten to noon|counts the raffle tickets|waters the tubs by the door|fetches the chairs from the hall|writes to the baker about rolls".split("|")
EXLIST = "Here comes the list for the summer fair, just so that you have it:\n" + "\n".join(f"{k}. {WHO[k * 7 % 10]} {WHAT[k * 3 % 7]}, week {k % 9 + 1}, room {k * 13 % 40}." for k in range(1, 181))
EXF = [("The spare key of the greenhouse hangs behind the blue watering can.", "Where does the spare key of the greenhouse hang?", "watering can"), ("My piano teacher is called Odalys Brandt.", "What is my piano teacher called?", "odalys|brandt"), ("The dentist moved my appointment to the 14th of March at 8:20.", "When is my appointment with the dentist?", "14")]

NEXT = [("The dentist moved my appointment to the 14th of March at 8:20.", "When is my appointment with the dentist?", "14", "At what time?", "8:20"), ("We rented a cottage called Heron Lodge for 940 euros.", "What is the cottage called that we rented?", "heron", "What does it cost?", "940"),
        ("My sister Judith works as a glassblower in Murano.", "What does my sister Judith work as?", "glass", "In which town?", "murano"), ("The parcel for Mr Okafor weighs 7 kilos and stands in the cellar.", "Where does the parcel for Mr Okafor stand?", "cellar", "And how heavy is it?", "7|seven"),
        ("Our cat Pepper is 13 years old and has only one eye.", "How old is our cat Pepper?", "13|thirteen", "What is special about her eyes?", "one eye|one-eyed|single eye|only one"), ("The choir rehearses on Wednesday in the old mill.", "On which day does the choir rehearse?", "wednesday", "And where?", "mill"),
        ("The red suitcase holds the tent, the blue suitcase holds the stove.", "What does the red suitcase hold?", "tent", "And the blue one?", "stove"), ("Uncle Bertil lent me 260 crowns, to be paid back in October.", "How much did uncle Bertil lend me?", "260", "By when do I have to pay it back?", "october"),
        ("The night train to Vienna leaves from platform 11 at 22:48.", "From which platform does the night train to Vienna leave?", "11|eleven", "And when does it leave?", "22:48|10:48"), ("My bicycle was painted orange by a man named Fausto.", "In which colour was my bicycle painted?", "orange", "Who did it?", "fausto"),
        ("The bakery order is 24 rolls and a plum cake.", "How many rolls are in the bakery order?", "24|twenty-four", "And which cake?", "plum"), ("The landlord raised the rent of the garage to 85 euros from January on.", "To what did the landlord raise the rent of the garage?", "85", "From when on?", "january")]
def chat_next(k, size):
    """A looked-up fact, then a short question about the same turn: does it still know what it was shown?"""
    r = random.Random(f"next-{k}-{size}"); f, q, g, q2, g2 = NEXT[k % 12]; h, _, _, _ = chat_all(k, size); at = 2 * r.randrange(0, max(1, len(h) // 2 * 5 // 10)); h = h[:at] + [dict(role="user", content=f), dict(role="assistant", content="Noted.")] + h[at:]
    f_, q_, g_, q2_, g2_ = NEXT[(k * 5 + 4 + k // 12) % 12] if NEXT[(k * 5 + 4 + k // 12) % 12][0] != f else NEXT[(k + 3) % 12]; at = 2 * r.randrange(0, max(1, len(h) // 2 * 5 // 10)); h = h[:at] + [dict(role="user", content=f_), dict(role="assistant", content="Noted.")] + h[at:]
    first = [("fact, same words", q, g, "", [f]), ("next question about it", q2, g2, "", [f])]; second = [("second fact", q_, g_, "", [f_]), ("next question about the second", q2_, g2_, "", [f_])]; talk = [("small talk", "What is the capital of Peru?", "lima", "", [])]
    return h, (first + talk + second if k % 2 else talk + first + second), {}, []
NQ = json.load(open(os.path.join(HERE, "nq.json")))
def chat_long(k, size):
    """Up to a.parts stored parts: many LongMemEval chats, facts and corrections planted all over, then small talk, general questions and the facts."""
    parts = PARTS[k % len(PARTS)]; r = random.Random(f"long-{k}-{parts}"); h = []; n = 0
    while n < parts:
        for i in r.sample(range(len(ALLQ)), 30):
            for t in ALLQ[i]["haystack_sessions"]:
                ses = [dict(role=x["role"], content=x["content"]) for x in t if (x["content"] or "").strip()]; ses = ses[1:] if ses and ses[0]["role"] == "assistant" else ses; ses = ses[:len(ses) // 2 * 2]
                if any(x["role"] != ("user", "assistant")[j % 2] for j, x in enumerate(ses)): continue
                h += ses; n += sum(max(1, len(x["content"]) // 1500 + 1) for x in ses) / 2 * 1.25
                if n >= parts: break
            if n >= parts: break
    pairs = len(h) // 2; fs = [FS[(k * 5 + j * 7) % 24] for j in range(3)]; cs = [F3.CS[(k * 5 + j * 7 + 2) % 24] for j in range(3)]; spots = {}
    for f in fs: spots.setdefault(r.randrange(pairs), []).append(f[0])
    for c in cs: a_, b_ = sorted(r.sample(range(pairs), 2)); spots.setdefault(a_, []).append(c[0]); spots.setdefault(b_, []).append(c[1])
    H = []
    for i in range(pairs): [H.extend([dict(role="user", content=t), dict(role="assistant", content="Noted.")]) for t in spots.get(i, [])]; H += h[2 * i:2 * i + 2]
    t = [TALK[(k * 2 + j) % 12] for j in range(2)]; nq = [NQ[(k * 3 + j) % len(NQ)] for j in range(3)]
    qs = [("fact, same words", f[1], f[2], "", [f[0]]) for f in fs] + [("correction, same words", c[2], c[4], c[3], [c[1], c[0]]) for c in cs] + [("general question", q, g, "", []) for q, g in nq]; r.shuffle(qs)
    for x in t: at = r.randrange(len(qs) + 1); at = next((i for i in range(at, len(qs) + 1) if i == len(qs) or qs[i][0] != "follow-up"), at); qs[at:at] = [("small talk", x[0], x[1], "", []), ("follow-up", x[2], x[3], "", [])]
    return H, qs, {}, []
PARTS = [int(x) for x in os.environ.get("J_PARTS", "500,2000").split(",")]
chat_all = chat
def chat(k, size):
    if a.mode == "next": return chat_next(k, size)
    if a.mode == "long": return chat_long(k, size)
    if a.mode != "ex": return chat_all(k, size)
    f, q, g = EXF[k % 3]; h = [dict(role=r, content=t) for line in EXTALK.replace("FACT", f).split("\n") for r, t in zip(("user", "assistant"), line.split("|"))]
    return h + [dict(role="user", content=EXLIST), dict(role="assistant", content="Thank you, I have the list.")], [("small talk", "How many legs does a spider have?", "eight|8", "", []), ("fact, third question", q, g, "", [f]), ("follow-up", "Thanks!", "", "", [])], {}, []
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
    save(tid, n[0], "user", TEXT(q)); n[0] += 1; hist.append(dict(role="user", content=q)); SENT.clear(); REPLIES.clear(); DIFF.clear(); WAITS.clear(); SHADOW.clear(); TIM.clear(); T0[0] = time.time()
    r = ask(dict(model=a.repo, messages=hist, stream=True, stream_options={"include_usage": True}, context_overflow="truncate_oldest", **SAMPLE, **({"seed": a.seed} if a.seed > 0 else {}), thread_id=tid, session_id=tid, enable_thinking=bool(a.effort), permission_mode="off", bypass_permissions=False, sandbox_level="high", background_tool_calls=True, max_tokens=b._effective_context_length, studio_tool_history=any(m["role"] == "tool" for m in hist), enable_tools=not OFF[0], enabled_tools=[] if OFF[0] else PAGE_TOOLS, auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=600), a.limit)
    parts = []
    for i, name, args, res, before, th in r["out"]:   # the page sends its tool cards back, the automatic look-up too
        if th: parts.append({"type": "reasoning", "text": th})
        if before: parts += TEXT(before)
        hist += [dict(role="assistant", content=before or None, **({"reasoning_content": th} if th else {}), tool_calls=[dict(id=i, type="function", function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))]), dict(role="tool", tool_call_id=i, name=name, content=res)]; parts.append({"type": "tool-call", "toolCallId": i, "toolName": name, "args": args, "argsText": json.dumps(args, ensure_ascii=False), "result": res})
    said = re.sub(r"<think>.*?</think>", "", r["text"][r["taken"]:], flags=re.S).strip() or "(no answer)"; hist.append(dict(role="assistant", content=said, **({"reasoning_content": r["think"]} if r["think"] else {}))); save(tid, n[0], "assistant", parts + ([{"type": "reasoning", "text": r["think"]}] if r["think"] else []) + TEXT(said), r["trunc"] or None); n[0] += 1; r["said"] = said; return r
OFF = [False]
def where(key, text):
    t = text.lower(); return any(re.search(rf"(?<![0-9a-z.,:]){re.escape(x)}(?![0-9])" if x[:1].isdigit() else rf"\b{re.escape(x)}", t) for x in key.split("|") if x)
def places(ms, told):
    """Where each statement stands in the first request: Studio's notes, a look-up of this turn, one of an earlier turn, or a turn still kept."""
    last = max((i for i, m in enumerate(ms) if m["role"] == "user"), default=0); res = []
    for t in told:
        at = set()
        for i, m in enumerate(ms):
            c = m.get("content"); c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False); x, y = c.find("<carried_forward>"), c.find("</carried_forward>")
            if x >= 0 and t in c[x:y if y > 0 else None]: at.add("notes")
            if t in (c[:x] + c[y:] if x >= 0 else c): at.add("look-up now" if m["role"] == "tool" and i > last else "tool before" if m["role"] == "tool" else "turn")
        res.append(sorted(at))
    return res
print("ARM", os.environ.get("J_RULE"), "HOME", os.environ["UNSLOTH_STUDIO_HOME"], flush=True)
for ctx in map(int, a.cells.split(",")):
    ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, a.repo, ctx, b._effective_context_length, "tools", b.supports_tools, flush=True); assert ok and b.supports_tools
    for k in ([int(a.part[1:])] if a.part[:1] == "c" else range(int(a.part) if a.part.isdigit() else 36)):
        if time.time() - START > a.budget_min * 60: print("BUDGET reached at", ctx, k, flush=True); os._exit(0)
        OFF[0] = a.mode == "ex" and k > 2; h, qs, files, values = chat(k, ctx); tid = f"later-{ctx}-{k}-{abs(a.seed)}"; n = new(tid, h, files)
        for at, (kind, q, key, old, told) in enumerate([("opener", "Name one thing that is yellow. One word.", "", "", [])] + qs, 1):
            r = turn(tid, h, n, q); tok = lambda f: sum(x.get(f) or 0 for x in REPLIES); ms = SENT[0]["messages"] if SENT else []; said = r["said"]
            rec = dict(tim={x: [y[0], round(y[1], 4)] for x, y in TIM.items()}, tools_off=OFF[0], prompt=[dict(m) for m in ms][-8:] if a.mode == "ex" and a.seed == 1 else None, model=a.repo, arm=a.arm, ctx=ctx, chat=k, seed=a.seed, at=at, kind=kind, q=q, key=key, ok=where(key, said) if key else None, old=bool(old) and where(old, said) and not where(key, said), old_any=bool(old) and where(old, said), told=places(ms, told), leak=[v for v in values if kind in ("small talk", "follow-up", "task with a tool") and v != key and where(v, said)], auto=r["auto"], own=r["own"], names=[c[0] for c in r["calls"]], cut=bool(r["trunc"].get("checkpoint_started")), recalled=r["trunc"].get("recalled_chunks"), left=len(r["trunc"].get("left_recalls") or []), parts=PARTS[k % len(PARTS)] if a.mode == "long" else None, rule=[dict(x) for x in SHADOW], six_tools=True, requests=len(SENT), diff=DIFF[:1], tools=TOOLS[-1:], first_cached=(REPLIES[0].get('cache_n') if REPLIES else None), first_read=(REPLIES[0].get('prompt_n') if REPLIES else None), dropped=r['trunc'].get('dropped_messages'), sent=[x["sha"] for x in SENT], read=tok("prompt_n"), cached=tok("cache_n"), written=tok("predicted_n"), prompt_ms=tok("prompt_ms"), predicted_ms=tok("predicted_ms"), first=r["first"], secs=r["secs"], waited=waited({"terminal", "python"}), tools_s=[[w[0], round(w[2] - w[1], 2)] for w in WAITS][:12], gaps=r["gaps"][:8], thought=r["thought"], err=r["err"], timeout=r["timeout"], said=said[:4000], look=next((m["content"][:2500] for m in reversed(ms) if m["role"] == "tool"), "") if r["auto"] and k < 4 else "")
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush(); print("ROW", a.arm, ctx, k, at, kind, "ok" if rec["ok"] else "--", "OLD" if rec["old"] else "", "cut", rec["cut"], "auto", rec["auto"], "own", len(rec["own"]), "read", rec["read"], rec["secs"], repr(said[:60]), rec["err"][:80], flush=True)
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
