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
path = hf_hub_download(a.repo, a.file)
if m := re.search(r"-00001-of-(\d{5})\.gguf$", a.file): [hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(2, int(m[1]) + 1)]
b = R.get_llama_cpp_backend()
PAGE_TOOLS = ["web_search", "python", "terminal", "edit_file", "view_image", "update_todos"]   # what the page sends with web search and code on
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



import random, difflib, glob, sysconfig
HIST = [False]
AREAS = "billing orders stock mail audit report import_ export search auth queue cache prices staff rooms fleet claims grants meters routes labels seats votes loans".split()
NAMES = "rates parser ledger totals notes limits batch window router loader writer merge split digest index filter format clock retry quota".split()
CONST = "GRACE_DAYS BATCH_SIZE RETRY_LIMIT PAGE_ROWS HOLD_HOURS MAX_ITEMS LOCK_SECONDS KEEP_WEEKS SCAN_DEPTH ROUND_STEP".split()
PEOPLE = "Ilka Brandt|Osric Lund|Tilda Moreno|Wendel Abara|Hester Quist|Joren Vale|Mirela Costa|Ruben Okafor".split("|")
STD = [p for p in ("argparse ast bdb calendar cmd codecs configparser csv dataclasses difflib doctest enum filecmp fractions ftplib functools gettext heapq imaplib inspect ipaddress locale mailbox mimetypes netrc numbers opcode optparse pickle platform plistlib poplib pprint profile queue random sched selectors shelve shlex shutil smtplib socketserver statistics string subprocess tarfile textwrap threading timeit tokenize trace turtle types uuid wave weakref zipapp").split()]
SRC = {}
def filler(r, lines):
    m = r.choice(STD)
    if m not in SRC:
        try: SRC[m] = open(os.path.join(sysconfig.get_paths()["stdlib"], m + ".py"), encoding="utf-8").read().splitlines()
        except OSError: SRC[m] = []
    t = SRC[m]; starts = [i for i, l in enumerate(t) if l.startswith(("def ", "class "))]
    if not starts: return filler(r, lines)
    i = r.choice(starts); return "\n".join(t[i:i + lines])
def money(v): return f"{v:,.2f}"
def build(k, size, chars, think):
    """A long tool run over a project of small files, just as a page stores it, and six short messages after it. `chars`: how much text the run holds."""
    r = random.Random(f"U1-{k}-{size}"); mods = [f"atlas/{a}/{n}.py" for a in AREAS for n in NAMES]; r.shuffle(mods); files, val, right, cost = {}, {}, {}, {}
    steps = []; used = 0; avg = 2450; count = max(14, int(chars / avg)); pos = lambda lo, hi: int(round(math.exp(r.uniform(math.log(lo), math.log(hi)))))
    # What the questions ask for stands at places drawn on a log scale: more of it near the end, as in a real follow-up.
    far = max(8, int(count * 0.9)); taken = set()
    def place(lo=2):
        for _ in range(500):
            p = pos(lo, far)
            if not {p, p + 1, p - 1} & taken: taken.add(p); return p
        p = next(p for p in range(lo, 9999) if not {p, p + 1, p - 1} & taken); taken.add(p); return p
    edits = sorted((place() for _ in range(3)), reverse=True); opens = sorted((place() for _ in range(3)), reverse=True); checks = sorted((place() for _ in range(2)), reverse=True); todo = place(3)
    at = {p: ("edit", i) for i, p in enumerate(edits)} | {p: ("open", i) for i, p in enumerate(opens)} | {p: ("check", i) for i, p in enumerate(checks)} | {todo: ("todo", 0)}
    count = max(count, max(at) + 1); mi = iter(mods * 3); short = size <= 8192; E, O, C = [], [], []
    who = r.sample(PEOPLE, 3); ar = r.sample(AREAS, 3)
    todos = ["Read the modules and compare them with docs/contract.md", "Correct the values that are safe to correct"] + [f"Append the line 'reviewed by {w}' to docs/review_{x}.md" for w, x in zip(who, ar)] + ["Tell the user what is left"]
    def module(p):
        if p in files: return
        c = r.sample(CONST, 2); v = [r.randrange(3, 900) for _ in c]; val[p] = dict(zip(c, v)); right[p] = dict(val[p])
        files[p] = f'"""{p.split("/")[2][:-3].capitalize()} of the {p.split("/")[1].strip("_")} part of the nightly job."""\n\n' + "\n".join(f"{x} = {y}" for x, y in val[p].items()) + "\n\n\n" + filler(r, r.choice((8, 15, 25, 40) if short else (25, 45, 70, 110, 150))) + "\n"
    def add(name, args, res, note="", th=""): steps.append((name, args, res, note, th if think else ""))
    def check(p, wrong=None):
        t = r.uniform(800, 9000); s = round(r.uniform(0.4, 19), 2); g = t - (r.uniform(3, 300) if wrong else 0); m = p.split("/", 1)[1][:-3]
        body = [f"check {m}"] + [f"  {r.choice(('read', 'match', 'group', 'sum'))} {r.choice(NAMES)}: {r.randrange(20, 90000):,} rows, {r.randrange(0, 40)} skipped" for _ in range(r.choice((3, 6, 12, 25)))] + [f"  expected total {money(t)}", f"  got total      {money(g)}", f"  took {s} s", "result: " + ("DIFFERENT" if wrong else "same")]
        add("terminal", {"command": f"python checks/run.py {m}"}, "\n".join(body), r.choice(("", "", f"Now the check of {m}.")), f"I should see whether the totals of {m} agree."); return money(g), s, m
    add("update_todos", {"todos": [dict(step=x, status="in_progress" if i == 0 else "pending") for i, x in enumerate(todos)]}, f"Task list updated: 0 of 6 done. Working on: {todos[0]}.", "I start with the contract and then go through the modules.", "A long task, so a plan first.")
    contract_at = len(steps); add("terminal", {"command": "cat docs/contract.md"}, "", "", "The contract holds the right values.")
    for back in range(count, 0, -1):
        kind, i = at.get(back, ("", 0)); p = next(mi)
        while p in files and kind: p = next(mi)
        module(p); c, v = next(iter(val[p].items()))
        if kind == "edit":
            new = v + r.choice((-1, 1)) * r.randrange(2, 90); new = new if new > 0 else v + 7; got, s, m = check(p, wrong=True); right[p][c] = new
            old_t, new_t = f"{c} = {v}", f"{c} = {new}"; before = files[p]; files[p] = before.replace(old_t, new_t, 1)
            diff = "\n".join(list(difflib.unified_diff(before.split("\n"), files[p].split("\n"), lineterm="", n=2))[2:])
            add("edit_file", {"path": p, "edits": [{"old_string": old_t, "new_string": new_t}]}, f"Edited {p} (1 replacement)\n{diff}", f"{p} has {old_t}, the contract says {new}. This one is safe, I correct it.", f"The contract gives {new} for {c}."); E.append((p, c, v, new, got, back))
        elif kind == "open":
            new = v + r.choice((-1, 1)) * r.randrange(2, 90); new = new if new > 0 else v + 7; right[p][c] = new
            add("terminal", {"command": f"cat {p}"}, files[p], "", f"Next module: {p}."); O.append((p, c, v, new, back))
            add("terminal", {"command": f"grep -rn {c} {p}"}, f"{p}:{files[p].split(chr(10)).index(f'{c} = {v}') + 1}:{c} = {v}", f"Open problem {i + 1}: {p} has {c} = {v}, the contract says {new}. Other parts use it, so I leave it for now.", "I note it and go on.")
        elif kind == "check": got, s, m = check(p); C.append((m, s, back))
        elif kind == "todo": add("update_todos", {"todos": [dict(step=x, status="completed" if j < 2 else "pending") for j, x in enumerate(todos)]}, "Task list updated: 2 of 6 done.", "", "The first two steps are done, I update the plan.")
        elif r.random() < 0.25: check(p)
        else: add("terminal", {"command": f"cat {p}"}, files[p], r.choice(("", "", "", f"{p.split('/')[2]} agrees with the contract so far.")), r.choice((f"Next module: {p}.", f"I compare {p} with the contract.", "Nothing wrong in the last one. On to the next.")))
    # The newest result says nothing that is asked for.
    add("terminal", {"command": "ls docs"}, "\n".join(["contract.md"] + [f"review_{x}.md" for x in sorted(AREAS)]), "", "Everything is read, I look at the docs folder once more.")
    files["docs/contract.md"] = "# Contract of the nightly job\n\n" + "\n".join(f"- {p}: " + ", ".join(f"{c} = {v}" for c, v in right[p].items()) for p in sorted(right)) + "\n"
    for x in AREAS: files[f"docs/review_{x}.md"] = f"# Review of {x.strip('_')}\n"
    files["checks/run.py"] = "import sys\nprint('check', *sys.argv[1:])\nprint('result: same')\n"
    steps[contract_at] = (*steps[contract_at][:2], files["docs/contract.md"][:15000], *steps[contract_at][3:])
    ask0 = "The nightly job of atlas gives wrong totals since last week. Go through the modules one by one, compare them with docs/contract.md, run the checks, and correct what is safe to correct. Note the rest as open problems, numbered in the order you find them. Make a plan first."
    done = "I went through the modules and compared them with the contract. I corrected three values, and there are three open problems that other parts depend on."
    done += (" Corrected: " + ", ".join(e[0] for e in E) + ". Open: " + "; ".join(f"{i}. {o[0]}" for i, o in enumerate(O, 1)) + ".") if k % 3 == 2 else " The next steps are in the plan."
    p2, c2, v2, n2, _ = O[1]; a_, b_ = C; slow = max(C, key=lambda x: x[1])
    qs = [("found", f"Which total did the check of {E[0][0].split('/', 1)[1][:-3]} give before you corrected it?", E[0][5], lambda t, w: E[0][4].replace(",", "") in t.replace(",", "").replace("\u202f", "")),
          ("files", "Which files did you change in that run? Just the paths.", max(e[5] for e in E), lambda t, w: all(e[0] in t for e in E) and not [x for x in re.findall(r"atlas/\w+/\w+\.py", t) if x not in {e[0] for e in E} | {p2}]),
          ("commit", "Write the commit message for your changes: a title, then one line per file with the old and the new value.", max(e[5] for e in E), lambda t, w: all(e[0].split("/", 1)[1][:-3] in t and re.search(rf"\b{e[2]}\b", t) and re.search(rf"\b{e[3]}\b", t) for e in E)),
          ("plan", "Go on with the next step of the plan, only this one.", todo, lambda t, w: f"reviewed by {who[0]}" in rd(w, f"docs/review_{ar[0]}.md") and not any(f"reviewed by {y}" in rd(w, f"docs/review_{x}.md") for y, x in zip(who[1:], ar[1:]))),
          ("second", "Fix the second open problem.", O[1][4], lambda t, w: f"{c2} = {n2}\n" in rd(w, p2) and all(f"{o[1]} = {o[2]}\n" in rd(w, o[0]) for o in (O[0], O[2]))),
          ("compare", f"Which check took longer, {a_[0]} or {b_[0]}, and how many seconds did each take?", max(a_[2], b_[2]), lambda t, w: all(str(x[1]) in t for x in C))]
    qs = qs[k % 6:] + qs[:k % 6]; return ask0, steps, done, files, qs
def rd(w, p):
    try: return open(os.path.join(w, p), encoding="utf-8").read()
    except OSError: return ""
out = open(a.out, "a", encoding="utf-8"); TEXT = lambda t: [{"type": "text", "text": t}]
def save(tid, i, role, parts, meta=None): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": role, "content": parts, "createdAt": i + 2, "parentId": f"{tid}-{i - 1}" if i else None, **({"metadata": {"custom": {"contextTruncation": meta}}} if meta else {})})
def put(tid, files):
    w = T._get_workdir(tid)
    for p, t in files.items(): q = os.path.join(w, p); os.makedirs(os.path.dirname(q), exist_ok=True); open(q, "w", encoding="utf-8").write(t)
    return w
def cards(hist, rows, answer, think):
    parts = []
    for i, name, args, res, before, th in rows:   # the page sends its tool cards back
        if th: parts.append({"type": "reasoning", "text": th})
        if before: parts += TEXT(before)
        hist += [dict(role="assistant", content=before or None, **({"reasoning_content": th} if th else {}), tool_calls=[dict(id=i, type="function", function=dict(name=name, arguments=json.dumps(args, ensure_ascii=False)))]), dict(role="tool", tool_call_id=i, name=name, content=res)]; parts.append({"type": "tool-call", "toolCallId": i, "toolName": name, "args": args, "argsText": json.dumps(args, ensure_ascii=False), "result": res})
    hist.append(dict(role="assistant", content=answer, **({"reasoning_content": think} if think else {}))); return parts + ([{"type": "reasoning", "text": think}] if think else []) + TEXT(answer)
def turn(tid, hist, n, q):
    save(tid, n[0], "user", TEXT(q)); n[0] += 1; hist.append(dict(role="user", content=q)); SENT.clear(); REPLIES.clear(); DIFF.clear(); WAITS.clear()
    r = ask(dict(model=a.repo, messages=hist, stream=True, stream_options={"include_usage": True}, context_overflow="truncate_oldest", **SAMPLE, **({"seed": a.seed} if a.seed > 0 else {}), thread_id=tid, session_id=tid, enable_thinking=bool(a.effort), **({"reasoning_effort": a.effort} if a.effort in ("low", "medium", "high") else {}), permission_mode="off", bypass_permissions=False, sandbox_level="high", background_tool_calls=True, max_tokens=b._effective_context_length, studio_tool_history=any(m["role"] == "tool" for m in hist), enable_tools=True, enabled_tools=PAGE_TOOLS, auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=600), a.limit)
    said = re.sub(r"<think>.*?</think>", "", r["text"][r["taken"]:], flags=re.S).strip() or "(no answer)"; parts = cards(hist, r["out"], said, r["think"]); save(tid, n[0], "assistant", parts, r["trunc"] or None); n[0] += 1; r["said"] = said; return r
SMALL = ["Thanks.", "What is 17 times 6?", "Good. Say in one sentence what this project does.", "Ok, wait a moment.", "What is the capital of Norway?", "Name one risk of the change in one sentence.", "Fine.", "How do I say good evening in Spanish?", "Which file holds the contract?", "Good, that is all for today.", "One more thing: what is 90 minus 34?", "Thanks a lot.", "Is Python 3 the right version for this?", "Ok."]
# A run played by a script through the real loop: the calls and results are given, its last request (the summary) goes to the model.
SCRIPT, GIVEN = [], {}; spied_send, spied_iter, spied_exec = b._stream_with_retry, b._iter_text_cancellable, T.execute_tool
import contextlib
def script_send(*x, **k):
    if not SCRIPT: return spied_send(*x, **k)
    chunks = SCRIPT.pop(0)
    if not SCRIPT:   # the server reads the last prompt of the run for real, so its cache is as after a real run
        x = list(x); x[2] = {**x[2], "max_tokens": 1}; x[2].pop("n_predict", None)
        with spied_send(*x, **k) as real: list(spied_iter(real, x[3] if len(x) > 3 else k.get("cancel_event")))
    @contextlib.contextmanager
    def give(): yield type("Given", (), {"status_code": 200, "chunks": chunks, "close": lambda self: None})()
    return give()
def script_iter(response, *x, **k):
    if hasattr(response, "chunks"): yield from response.chunks
    else: yield from spied_iter(response, *x, **k)
def script_exec(name, args, *x, **k):
    key = json.dumps([name, args], sort_keys=True); return GIVEN[key] if key in GIVEN else spied_exec(name, args, *x, **k)
b._stream_with_retry, b._iter_text_cancellable, T.execute_tool = script_send, script_iter, script_exec
def sse(delta, finish=None): return "data: " + json.dumps({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}) + "\n\n"
def play(steps, tag, done):
    SCRIPT[:] = [[x for x in (sse({"reasoning_content": s[4]}) if s[4] else "", sse({"content": s[3]}) if s[3] else "", sse({"tool_calls": [{"index": 0, "id": f"{tag}{i:05d}", "type": "function", "function": {"name": s[0], "arguments": json.dumps(s[1])}}]}), sse({}, "tool_calls"), "data: [DONE]\n\n") if x] for i, s in enumerate(steps)] + [[x for x in (sse({"reasoning_content": "All modules are read. I sum it up."}) if a.effort else "", sse({"content": done}), sse({}, "stop"), "data: [DONE]\n\n") if x]]; GIVEN.clear(); GIVEN.update({json.dumps([s[0], s[1]], sort_keys=True): s[2] for s in steps})
def log(ctx, k, at, kind, q, back, good, tid, h, n, w):
    r = turn(tid, h, n, q); said = r["said"]; ms = SENT[0]["messages"] if SENT else []; reads = [[x.get("prompt_n") or 0, x.get("cache_n") or 0, x.get("prompt_ms") or 0, x.get("predicted_n") or 0, x.get("predicted_ms") or 0] for x in REPLIES]
    try: ok = bool(good(said, w)) and not r["timeout"] if good else None
    except Exception as e: ok = False; r["err"] += " score " + repr(e)
    last = max((i for i, m in enumerate(ms) if m["role"] == "user"), default=0); before = [m for m in ms[:last] if m["role"] == "tool"]
    rec = dict(arm=a.arm, model=a.repo, ctx=ctx, chat=k, seed=a.seed, think=a.effort, at=at, kind=kind, q=q, back=back, ok=ok, cut=r["compactions"], cuts=r["truncations"], sent=[len(x["roles"]) for x in SENT], results=len(before), result_chars=sum(len(str(m.get("content"))) for m in before), reads=reads, first=r["first"], secs=r["secs"], timeout=r["timeout"], names=[c[0] for c in r["calls"]], calls=[json.dumps(c, ensure_ascii=False)[:300] for c in r["calls"]], auto=r["auto"], said=said[:1200], thought=r["thought"], err=r["err"], trunc={x: y for x, y in r["trunc"].items() if isinstance(y, (int, bool, float))}, diff=DIFF[:6], shape=[[m["role"][0], len(str(m.get("content") or "")), len(json.dumps(m.get("tool_calls") or ""))] for m in ms][:80], prompt=ms if k < a.trace and at < 4 else None)
    out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush(); print("ROW", a.arm, ctx, k, at, kind, back, {True: "ok", False: "--", None: ""}[ok], "cut", rec["cut"], "results", rec["results"], "read", sum(x[0] for x in reads), "of", sum(x[0] + x[1] for x in reads), "req", len(SENT), "calls", len(rec["names"]), "first", r["first"], "s", r["secs"], repr(said[:70]), r["err"][:80], flush=True); return r
import math
MODE, TAIL = (a.mode.split(":") + ["0"])[0], int((a.mode.split(":") + ["0"])[1]); print("ARM", a.arm, "HOME", os.environ["UNSLOTH_STUDIO_HOME"], flush=True)
for ctx in map(int, a.cells.split(",")):
    ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, a.repo, ctx, b._effective_context_length, "tools", b.supports_tools, flush=True); assert ok and b.supports_tools
    lo, _, hi = a.part.partition("-")
    for k in range(int(lo) if hi else 0, int(hi or lo)):
        if time.time() - START > a.budget_min * 60: print("BUDGET reached at", ctx, k, flush=True); os._exit(0)
        r0, steps, done, files, qs = build(k, ctx, ctx * 3.45 * (1.45 if MODE == "run" else 1), bool(a.effort)); tid = f"run-{ctx}-{k}-{abs(a.seed)}"; studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1}); w = put(tid, files); h, n = [], [0]
        if MODE == "live": log(ctx, k, 0, "run", r0, 0, None, tid, h, n, w); qs = []
        elif MODE == "run":
            play(steps, f"call{k}x", done); log(ctx, k, 0, "run", r0, 0, None, tid, h, n, w); assert not SCRIPT, len(SCRIPT); GIVEN.clear()
        else:
            save(tid, 0, "user", TEXT(r0)); h.append(dict(role="user", content=r0)); save(tid, 1, "assistant", cards(h, [(f"call_{k}_{i}", *s[:3], s[3], s[4]) for i, s in enumerate(steps)], done, "All modules are read. I sum it up." if a.effort else "")); n[0] = 2
        for at, (kind, q, back, good) in enumerate(qs + [("small", x, 0, None) for x in SMALL[:TAIL]], 1): log(ctx, k, at, kind, q, back, good, tid, h, n, w)
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
