"""perf-b: the real tool loop with a scripted model. CPU seconds of Studio's own code (token counting taken
out), number of token counts, tokens each prompt shares with the one before (what a prompt cache keeps)."""
import argparse, contextlib, copy, hashlib, json, math, os, random, sys, tempfile, threading, time, collections
ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True); ap.add_argument("--tok", default=""); ap.add_argument("--gguf", default=""); ap.add_argument("--gen", type=int, default=1)
ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--calls", type=int, default=20)
ap.add_argument("--page", type=int, default=20000); ap.add_argument("--kind", default="mix")
ap.add_argument("--hist", type=int, default=0); ap.add_argument("--turns", type=int, default=1)
ap.add_argument("--temporary", action="store_true"); ap.add_argument("--no-tools", action="store_true"); ap.add_argument("--profile", default=""); ap.add_argument("--out", default="")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--label", default=""); ap.add_argument("--say", type=int, default=0); ap.add_argument("--repeat", type=int, default=1); ap.add_argument("--dump", default="")
a = ap.parse_args()
TMP = os.environ.get("P0_TMP") or tempfile.gettempdir()
os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="pb_", dir=TMP)
sys.path.insert(0, a.backend)
import jinja2
from tokenizers import Tokenizer
T = Tokenizer.from_file(a.tok + "/tokenizer.json") if a.tok else None
env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
def boom(m): raise ValueError(m)
env.globals["raise_exception"] = boom
template_text = open(a.tok + "/chat_template.jinja", encoding="utf-8").read() if a.tok else ""
TPL = env.from_string(template_text)
from core.inference import tools as T_
import core.inference.llama_cpp as L_
from core.rag import config, embeddings
from storage import studio_db
assert L_.__file__.startswith(a.backend), L_.__file__
config.EMBED_BACKEND = "sentence-transformers"
EMB = collections.Counter()
def vec(t):
    s = hashlib.sha256(t.encode()).digest(); r = [s[i % 32] / 255 for i in range(32)]; n = math.sqrt(sum(x * x for x in r)); return [x / n for x in r]
def enc(texts, **k):
    EMB["calls"] += 1; EMB["texts"] += len(texts); EMB["chars"] += sum(map(len, texts)); return [vec(t) for t in texts]
embeddings.encode = enc; embeddings.dim = lambda model_name=None: 32; embeddings.max_tokens = lambda model_name=None: None
embeddings.token_counter = lambda model_name=None: (lambda t: len(t) // 4)

rng = random.Random(3407)
V = ["".join(rng.choice("bcdfglmnprstv") + rng.choice("aeiou") for _ in range(rng.randint(1, 4))) for _ in range(6000)]
NAMES = [w.capitalize() for w in V[:900]]
ASKED = {}  # winner -> district, for the districts the question names
def size(i, chars): return chars if not a.seed else max(300, int(chars * random.Random(f"{a.seed}/{i}").uniform(0.3, 1.7)))
def page(i, chars):
    r = random.Random(i + 100003 * a.seed); chars = size(i, chars); out = [f"# Report {i} of the regional archive\n"]; n = len(out[0]); s = 0
    while n < chars:
        s += 1
        p = f"## {s}. {r.choice(NAMES)} {r.choice(NAMES)} District\nWinner: {r.choice(NAMES)} {r.choice(NAMES)}\nBudget: {r.randint(1000, 99999)}\n" + " ".join(r.choice(V) for _ in range(r.randint(15, 60))).capitalize() + ". " + " ".join(r.choice(V) for _ in range(r.randint(8, 40))).capitalize() + ".\n"
        out.append(p); n += len(p) + 1
    return "\n".join(out)[:chars]
def log(i, chars):
    r = random.Random(10**6 + i + 100003 * a.seed); chars = size(i, chars); lines = []; n = 0
    if i % 5 == 2:
        d = NAMES[r.randint(40, 51)]; lines.append(f"District {d}: winner {r.choice(NAMES)} {r.choice(NAMES)}, budget {r.randint(1000, 99999)}"); n += 60
    while n < chars:
        l = f"2026-01-{r.randint(1,28):02d} worker {r.randint(1,9)} step {len(lines)} loss {r.random():.4f} {r.choice(V)}"; lines.append(l); n += len(l) + 1
    return "\n".join(lines)
PAGES = {}
def dl(url, **k):
    i = int(url.rstrip("/").rsplit("-", 1)[1]); return ("text", url, PAGES.setdefault(i, page(i, a.page)))
T_._download_page = dl; T_._ddgs_text = lambda q, *x, **k: [{"title": f"Report {j}", "href": f"https://example.org/report-{j}", "body": page(j, 300)} for j in range(5)]

def render(messages, tools=None):
    ms = copy.deepcopy(messages)
    for m in ms:
        for c in m.get("tool_calls") or []:
            f = c["function"]
            if isinstance(f.get("arguments"), str): f["arguments"] = json.loads(f["arguments"] or "{}")
    return TPL.render(messages=ms, tools=tools or None, add_generation_prompt=True, enable_thinking=False)
COUNT = collections.Counter(); LOCK = threading.Lock(); SPENT = [0.0]; MEMO = collections.OrderedDict(); CACHE = {}
PIECE = {}
def ids(txt):
    out = []
    for p in __import__("re").split(r"(?=<\|im_start\|>|<\|im_end\|>|<\|turn>|<turn\|>|<\|tool_response>|<\|tool_call>|<\|start_header_id\|>)", txt):
        if not p: continue
        h = hashlib.sha256(p.encode("utf-8", "surrogatepass")).digest(); v = PIECE.get(h)
        if v is None: v = PIECE[h] = T.encode(p, add_special_tokens=False).ids
        out += v
    return out
WHO = collections.Counter(); SEEN = set()
def who(up=2):
    f = g = sys._getframe(up); names = []
    keep = {"attach": "notes", "cut": "cut", "_after_next_fit": "next_fit", "_after_larger_fit": "larger_fit", "_room_without_own_text": "own_text", "_fit_context": "FIT", "_archive_and_recall": "recall", "fit_checkpoint_context": "ckpt", "_settle": "settle", "_prefetch_fit_count": "prefetch", "_counted_overflow": "proof", "with_tool_receipts": "receipts", "_exact_prefix_chars": "cut_text", "_page_matches": "page_matches", "_page_end": "page_end", "_text_tokens": "piece", "told": "told", "_dense_char_limit": "dense", "_count": "prefetch", "_after_reset": "after_reset", "fit_without_reset": "noreset"}
    while f:
        n = keep.get(f.f_code.co_name)
        if n and n not in names: names.append(n)
        f = f.f_back
    if names: return ">".join(reversed(names))
    while g and not (g.f_code.co_filename.endswith("llama_cpp.py") and g.f_code.co_name not in ("_count_prompt", "_fit_count_tokens", "count_chat_tokens", "_llama_post_json", "_count_text", "<lambda>")): g = g.f_back
    return f"other {g.f_code.co_name}:{g.f_lineno}" if g else "other"
def ntok(txt, kind):
    t0 = time.thread_time()
    h = hashlib.sha256(txt.encode("utf-8", "surrogatepass")).digest()
    n = CACHE.get(h); COUNT[kind + "_again"] += n is not None; WHO[kind + ":" + who() + (" (again)" if n is not None else "")] += 1; WHO[kind + "_tokens:" + who()] += 0 if n is not None else len(txt) // 4
    if n is None: n = CACHE[h] = len(ids(txt))
    with LOCK:
        COUNT[kind + "_calls"] += 1; COUNT[kind + "_tokens"] += n; SPENT[0] += time.thread_time() - t0
    return n
def count_chat(messages, system=None, tools=None, *x, **k):
    t0 = time.thread_time(); key = json.dumps([messages, tools], ensure_ascii=False, default=str); w0 = time.thread_time() - t0
    with LOCK:
        SPENT[0] += w0; COUNT["asked"] += 1; hit = MEMO.get(key)
        if hit is not None: MEMO.move_to_end(key); return hit
    t0 = time.thread_time(); txt = render(messages, tools)
    with LOCK: SPENT[0] += time.thread_time() - t0
    n = ntok(txt, "chat")
    with LOCK:
        MEMO[key] = n
        while len(MEMO) > 8: MEMO.popitem(last=False)
    return n
if a.tok: T_._loaded_token_counter = lambda ctx: (lambda s, *_: ntok(s, "text")); T_._loaded_context_tokens = lambda: a.ctx
# time of the parts, own tokenizing taken out
PART = collections.defaultdict(lambda: [0, 0.0])
def timed(mod, name, label):
    f = getattr(mod, name, None)
    if f is None: return
    def g(*x, **k):
        t0, s0 = time.thread_time(), SPENT[0]
        try: return f(*x, **k)
        finally: PART[label][0] += 1; PART[label][1] += time.thread_time() - t0 - (SPENT[0] - s0)
    setattr(mod, name, g)
timed(L_, "_fit_context", "fit"); timed(L_, "_archive_and_recall", "archive_recall"); timed(L_, "_fit_without_reset", "fit_without_reset")
timed(T_, "_page_matches", "page_matches"); timed(T_, "_truncate_page_text", "cut_page")
import core.inference.checkpoint as K_
timed(K_, "fit_checkpoint_context", "checkpoint_fit")
try:
    import core.inference.turn_record as R_
    timed(R_._Draft, "attach", "notes"); timed(R_._Draft, "reserve", "reserve"); timed(R_.TurnRecord, "open", "open")
except ImportError: pass

if os.environ.get("PRICE_LOG"):
    pr0 = R_.TurnRecord.priced; ERR = []
    def priced(self, count, *x, **k):
        p = pr0(self, count, *x, **k)
        def q(ms):
            n = p(ms); t0 = dict(COUNT), dict(WHO), SPENT[0]; e = count(ms); COUNT.clear(); COUNT.update(t0[0]); WHO.clear(); WHO.update(t0[1]); ERR.append((n - e, e)); return n
        return q
    R_.TurnRecord.priced = priced
    import atexit; atexit.register(lambda: print("PRICE ERROR", len(ERR), "exact", sum(d == 0 for d, _ in ERR), "worst", min(ERR), max(ERR), "mean", sum(d for d, _ in ERR) / max(1, len(ERR)), sorted(d for d, _ in ERR if d)[:: max(1, len(ERR) // 25)]))
# scripted calls
CALLS = []
for i in range(a.calls):
    k = i % 4
    if a.kind == "pages": CALLS.append(("web_search", {"url": f"https://example.org/report-{i}"}))
    elif a.kind == "read_on": CALLS.append(("web_search", {"url": "https://example.org/report-7", **({"start": -1} if i else {})}))
    elif a.kind == "small": CALLS.append(("terminal", {"command": f"python3 -c 'print({i})' # {V[i % 6000]}"}))
    elif k == 0: CALLS.append(("web_search", {"query": f"report {i} regional archive {V[i % 6000]}"}))
    elif k == 3: CALLS.append(("terminal", {"command": f"python3 -c 'print({i})' # {V[i % 6000]}"}))
    else: CALLS.append(("web_search", {"url": f"https://example.org/report-{i}"}))
orig_exec = T_.execute_tool
def fake_exec(name, arguments, *x, **k):
    if name in ("terminal", "python"):
        i = int(arguments["command"].split("print(")[1].split(")")[0]); return T_._fit_result_to_room(log(i, min(a.page, 16000)), name) if False else log(i, min(a.page, 3000))
    return orig_exec(name, arguments, *x, **k)
import inspect
fake_exec.__signature__ = inspect.signature(orig_exec)
L_.execute_tool = T_.execute_tool = fake_exec
st = {"n": 0}; PROMPTS = []
def sse(d, fin=None): return "data: " + json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": fin}]}) + "\n"
SAY = " ".join(V[:a.say])
END = __import__("re").compile(r'"start": (\d+)')
def scripted(payload):
    t0 = time.thread_time()
    txt = render(payload["messages"], payload.get("tools")); PROMPTS.append(ids(txt)); TEXTS.append(txt)
    if a.dump: open(f"{a.dump}.{len(PROMPTS)-1}.txt", "w").write(txt)
    SPENT[0] += time.thread_time() - t0
    if not payload.get("tools") or st["n"] >= len(CALLS): return [sse({"content": "The answer is " + " ".join(V[:60])}), sse({}, "stop"), "data: [DONE]\n"]
    name, args = CALLS[st["n"]]; args = dict(args); cid = f"call_{st['n']}"; st["n"] += 1
    if args.get("start") == -1:
        at = END.findall(txt); args["start"] = int(at[-1]) if at else 1000 * st["n"]
    return [*([sse({"content": SAY})] if SAY else []), sse({"tool_calls": [{"index": 0, "id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}), sse({}, "tool_calls"), "data: [DONE]\n"]
B = L_.LlamaCppBackend
FITS = []; STEPS = []; LAST = [0.0]
if a.gguf:
    from routes.inference import get_llama_cpp_backend
    from core.inference.llama_cpp import GgufLoadIntent
    b = get_llama_cpp_backend()
    from core.inference.chat_templates import resolve_effective_chat_template_override
    # the template the app itself would use for this file
    OWN = resolve_effective_chat_template_override(model_identifier="unsloth/gemma-4-E2B-it-GGUF" if "gemma-4-E2B" in a.gguf else "unsloth/Qwen3.5-4B-GGUF", user_override=None) if os.environ.get("OWN_TPL") else None
    if not b.load_model(GgufLoadIntent(model_identifier="local/" + os.path.basename(a.gguf), gguf_path=a.gguf, n_ctx=a.ctx, disable_vision=True, n_parallel=1, chat_template_override=OWN)): raise SystemExit("FATAL load")
    print("LOADED", b._effective_context_length, "SERVER", b._find_llama_server_binary(), "TREE", L_.__file__, flush=True)
    if T_._loaded_token_counter(b._effective_context_length) is None: raise SystemExit("FATAL: no counter")
    a.ctx = b._effective_context_length
    real_count = b.count_chat_tokens
    def counted(messages, *x, **k):
        t0 = time.perf_counter()
        try: return real_count(messages, *x, **k)
        finally:
            with LOCK: COUNT["asked"] += 1; COUNT["count_ms"] += (time.perf_counter() - t0) * 1000
    b.count_chat_tokens = counted
    import httpx
    HTTP = collections.Counter(); WHOMS = collections.Counter(); post = httpx.Client.post
    def posted(self, url, *x, **k):
        t0 = time.perf_counter()
        try: return post(self, url, *x, **k)
        finally:
            w = who(1)
            with LOCK: WHOMS[w + "|n"] += 1; WHOMS[w + "|ms"] += (time.perf_counter() - t0) * 1000; HTTP[str(url).rsplit("/", 1)[-1]] += 1; HTTP[str(url).rsplit("/", 1)[-1] + "_ms"] += (time.perf_counter() - t0) * 1000
    httpx.Client.post = posted
    @contextlib.contextmanager
    def real_stream(client, url, payload, _e, headers=None, first_token_deadline=None, **k):
        gap = time.perf_counter() - LAST[0]
        body = {**payload, "stream": False, "max_tokens": a.gen, "temperature": 0.0}
        for key in ("stream_options", "return_progress", "n_predict", "max_completion_tokens"): body.pop(key, None)
        w0 = time.perf_counter(); res = {} if os.environ.get("NOGEN") else httpx.post(url, json=body, headers=headers or b._auth_headers, timeout=900, verify=False).json(); took = time.perf_counter() - w0
        t = res.get("timings") or {}
        STEPS.append(dict(ren=[HTTP.get(k, 0) for k in ("apply-template", "apply-template_ms", "tokenize", "tokenize_ms")], msgs=len(payload["messages"]), gap=round(gap, 4), took=round(took, 4), cache_n=t.get("cache_n"), prompt_n=t.get("prompt_n"), prompt_ms=t.get("prompt_ms"), tps=t.get("predicted_per_second"), err=str(res.get("error"))[:200] if "error" in res else None))
        if not payload.get("tools") or st["n"] >= len(CALLS): out = [sse({"content": "The answer is " + " ".join(V[:60])}), sse({}, "stop"), "data: [DONE]\n"]
        else:
            name, args = CALLS[st["n"]]; args = dict(args); cid = f"call_{st['n']}"; st["n"] += 1
            if args.get("start") == -1: at = END.findall(json.dumps(payload["messages"]).replace('\\"', '"')); args["start"] = int(at[-1]) if at else 1000 * st["n"]
            out = [sse({"tool_calls": [{"index": 0, "id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}), sse({}, "tool_calls"), "data: [DONE]\n"]
        PROMPTS.append(json.dumps(payload["messages"])); LAST[0] = time.perf_counter()
        yield type("R", (), {"status_code": 200, "chunks": out, "close": lambda s: None})()
else:
  b = B.__new__(B)
if not a.gguf:
  b._process, b._healthy, b._port, b._api_key, b._effective_context_length = object(), True, 48847, None, a.ctx
  b._supports_reasoning = b._reasoning_always_on = b._supports_preserve_thinking = False
  b._reasoning_style, b._chat_template, b._supports_tools = "enable_thinking", template_text, True
  B.supports_tools = property(lambda self: True)
  b._crash_reload_done = threading.Event(); b._crash_reload_done.set()
@contextlib.contextmanager
def stream(_c, _u, payload, _e, headers=None, first_token_deadline=None):
    t0 = time.thread_time(); p = copy.deepcopy(payload); SPENT[0] += time.thread_time() - t0
    yield type("R", (), {"status_code": 200, "chunks": scripted(p), "close": lambda s: None})()
def it(r, _e, first_token_deadline=None): yield from r.chunks
b._stream_with_retry, b._iter_text_cancellable = (real_stream if a.gguf else stream), it
if not a.gguf:
  def post_json(path, body):  # PIECES
    if path != "/tokenize": return None
    n = ntok(body["content"], "piece"); return {"tokens": [0] * n}
  b._llama_post_json = post_json
b._maybe_recover_from_mtp_crash = lambda *x, **k: False
if not a.gguf: b.count_chat_tokens = count_chat
want = ("web_search", "python", "terminal", "edit_file")
offered = [] if a.no_tools else [t for t in T_.ALL_TOOLS if t["function"]["name"] in want] + [T_.SEARCH_CONVERSATION_TOOL]
Q = "Go through the reports of the regional archive one by one. For each district named " + ", ".join(NAMES[k] for k in range(40, 52)) + " tell me the winner and the budget. Then compare the two largest budgets and write a short summary."
FACT = __import__("re").compile(r"(?:## \d+\. (\w+) (\w+) District\nWinner: (\w+ \w+)\nBudget: (\d+))|(?:District (\w+): winner (\w+ \w+), budget (\d+))")
WANT = set(NAMES[40:52])
def facts(txt):
    return {(m[3] or m[6]) + "/" + (m[4] or m[7]) for m in FACT.finditer(txt) if {m[1], m[2], m[5]} & WANT}
def held(txt, known):
    return sum(f.split("/")[0] in txt and f.split("/")[1] in txt for f in known)
TEXTS = []
def run(rep):
    tid = f"t{rep}"; st["n"] = 0; PROMPTS.clear(); CACHE.clear(); MEMO.clear(); COUNT.clear(); PART.clear(); EMB.clear(); WHO.clear(); FITS.clear(); STEPS.clear(); SPENT[0] = 0.0
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for k in range(a.hist): msgs += [{"role": "user", "content": f"Question {k}: " + page(5000 + k, 400)}, {"role": "assistant", "content": page(9000 + k, 1500)}]
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "local-model", "createdAt": 1})
    trunc = 0; resets = 0
    c0, w0 = time.process_time(), time.perf_counter()
    for turn in range(a.turns):
        msgs.append({"role": "user", "content": Q if turn == 0 else f"And now turn {turn}: what about {NAMES[60 + turn]}?"})
        c1 = time.process_time()
        for k, m in enumerate(msgs): studio_db.upsert_chat_message({"id": f"{tid}-{k}", "threadId": tid, "role": m["role"], "content": [{"type": "text", "text": m["content"]}], "createdAt": k + 2})
        c0 += time.process_time() - c1
        kw = dict(messages=[dict(m) for m in msgs], thread_id=None if a.temporary else tid, session_id=tid, context_overflow="truncate_oldest", context_policy="checkpoint")
        if a.no_tools: ev = b.generate_chat_completion_with_tools(tools=[], max_tool_iterations=0, permission_mode="off", **kw)
        else: ev = b.generate_chat_completion_with_tools(tools=offered, max_tool_iterations=2000, permission_mode="off", **kw)
        LAST[0] = time.perf_counter()
        for e in ev:
            if e.get("type") == "context_truncated": trunc += 1; resets += bool(e.get("checkpoint_started")); FITS.append([len(PROMPTS), bool(e.get("checkpoint_started"))])
        msgs.append({"role": "assistant", "content": "The answer is " + " ".join(V[:60])})
    cpu, wall = time.process_time() - c0, time.perf_counter() - w0
    if a.gguf:
        big = max([x["cache_n"] + x["prompt_n"] for x in STEPS if x["prompt_n"] is not None] or [0])
        r = dict(label=a.label, model=os.path.basename(a.gguf), ctx=a.ctx, calls=a.calls, page=a.page, kind=a.kind, hist=a.hist, turns=a.turns, tools=not a.no_tools, rep=rep, wall=round(wall, 3), steps=len(STEPS), resets=resets, trunc=trunc, fits=list(FITS),
            gap=round(sum(x["gap"] for x in STEPS), 3), prompt_s=round(sum(x["prompt_ms"] or 0 for x in STEPS) / 1000, 3), read=sum(x["prompt_n"] or 0 for x in STEPS), cached=sum(x["cache_n"] or 0 for x in STEPS), tps=[round(x["tps"] or 0, 1) for x in STEPS][-3:], longest=big,
            over=round(sum(x["took"] - ((x["prompt_ms"] or 0) + 1000 * a.gen / (x["tps"] or 1e9)) / 1000 for x in STEPS), 3), maxmsgs=max(x["msgs"] for x in STEPS), own_tpl=bool(OWN), counts={k: round(v) for k, v in COUNT.items()}, http={k: round(v) for k, v in HTTP.items()}, parts={k: [v[0], round(v[1], 4)] for k, v in PART.items()}, per=[(x["gap"], x["cache_n"], x["prompt_n"], x["prompt_ms"]) for x in STEPS], ren=[(x["msgs"], *map(round, x["ren"])) for x in STEPS], errs=[x["err"] for x in STEPS if x["err"]][:2], sha=hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest()[:16])
        r['whoms'] = {k: round(v) for k, v in WHOMS.items()}; WHOMS.clear(); HTTP.clear(); return r
    known = set(); at = []; resets_at = [f[0] for f in FITS if f[1]]; sums = [0, 0]; lost = []
    for q, txt in enumerate(TEXTS):
        if q in resets_at:
            at.append((q, len(PROMPTS[q]), held(txt, known), len(known)))
        known |= facts(txt); sums[0] += held(txt, known); sums[1] += len(known)
    TEXTS.clear()
    shared = new = 0; big = 0; per = []
    for p, q in zip([[]] + PROMPTS, PROMPTS):
        n = next((i for i, (x, y) in enumerate(zip(p, q)) if x != y), min(len(p), len(q))); shared += n; new += len(q) - n; big += len(q) - n > 0.5 * len(q); per.append(f'{n}/{len(q)}')
    return dict(label=a.label, ctx=a.ctx, calls=a.calls, page=a.page, kind=a.kind, hist=a.hist, turns=a.turns, tools=not a.no_tools, rep=rep, uniq=len(CACHE),
        cpu=round(cpu - SPENT[0], 4), cpu_all=round(cpu, 3), wall=round(wall, 3), steps=len(PROMPTS), resets=resets, trunc=trunc, fits=list(FITS), counts=dict(COUNT), emb=dict(EMB), who=dict(WHO.most_common()),
        parts={k: [v[0], round(v[1], 4)] for k, v in PART.items()}, prompt_tokens=shared + new, cached=shared, new=new, mostly_new=big, longest=max(map(len, PROMPTS)), per="", seed=a.seed, after=at, kept_all=sums,
        sha=hashlib.sha256(json.dumps(PROMPTS).encode()).hexdigest()[:16])
if a.profile:
    import cProfile, pstats
    pr = cProfile.Profile(); pr.enable(); r = run(0); pr.disable(); pstats.Stats(pr, stream=open(a.profile, "w")).sort_stats("cumulative").print_stats(90)
    print(json.dumps(r))
else:
    for rep in range(a.repeat):
        r = run(rep); print(json.dumps(r), flush=True)
        if a.out: open(a.out, "a").write(json.dumps(r) + "\n")
if a.gguf:
    b.unload_model()
