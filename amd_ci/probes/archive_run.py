"""One process: saved chats just before their first compaction. Seconds from request to first token, what is embedded when and in which thread, RAM and CPU of the backend in the pauses."""
import argparse, contextlib, inspect, importlib, json, os, random, sys, tempfile, threading, time
ap = argparse.ArgumentParser(); ap.add_argument("--backend", required=True); ap.add_argument("--label", default=""); ap.add_argument("--gguf", default=""); ap.add_argument("--repo", default="unsloth/Qwen3.5-4B-GGUF"); ap.add_argument("--tok", default=""); ap.add_argument("--chats", required=True); ap.add_argument("--dump", action="store_true")
a = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); T0 = time.perf_counter(); now = lambda: round(time.perf_counter() - T0, 3)
os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="ar_", dir=os.environ.get("P0_TMP") or None)
sys.path.insert(0, a.backend); sys.path.insert(1, HERE)
from utils import cpu_threads
if not os.environ.get("NO_CONFIGURE"): cpu_threads.configure_cpu_threads()  # as run.py does before anything imports OpenMP
print("THREADS quota", cpu_threads._cgroup_v2_cpu_quota(), cpu_threads._cgroup_v1_cpu_quota(), "cores", os.cpu_count(), "usable", len(os.sched_getaffinity(0)), {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}, flush=True)
import psutil
import core.inference.llama_cpp as L_
from core.rag import conversation_archive as CA, embeddings as EM, config as RC
from storage import studio_db
assert L_.__file__.startswith(a.backend), L_.__file__
LOG = []; mark = lambda *x: LOG.append([now(), *x])
enc = EM.encode_with_identity
if os.environ.get("STUB"):
    import numpy as np
    enc = lambda texts, **k: (np.ones((len(texts), 384), dtype="float32") / 384 ** 0.5, EM.embedding_identity(k.get("model_name")))
def encode(texts, **k):
    s, c = now(), used_cpu(); out = enc(texts, **k); LOG.append([s, "encode", threading.current_thread().name, len(texts), round(now() - s, 3), [t[len(t) // 2:][:50] for t in texts], round(used_cpu() - c, 2)]); return out
EM.encode_with_identity = encode
if hasattr(EM, "warm_if_cheap"):
    wic = EM.warm_if_cheap
    def warm_if(*x, **k):
        s = now(); r = wic(*x, **k); LOG.append([s, "early load", r, round(now() - s, 3)]); return r
    EM.warm_if_cheap = warm_if
if a.label == 'nonote': L_._note_before_compaction = lambda *x, **k: None  # the same code without the early work
arch = CA.archive_turns
def archive(*x, **k):
    s = now(); r = arch(*x, **k); LOG.append([s, "archive_turns", r, round(now() - s, 3)]); return r
CA.archive_turns = archive
reach = CA.reachable
def reachable():
    s = now(); r = reach(); LOG.append([s, "reachable", r, round(now() - s, 3)]); return r
CA.reachable = reachable
# the pauses: memory and processor time of the backend with its embedder, without the chat model's server
ME = psutil.Process()
def used_cpu():  # backend and embedder, all threads, without the chat model's server
    total = 0.0
    for p in [ME, *ME.children(recursive=True)]:
        try:
            if p.pid != CHATPID[0]: c = p.cpu_times(); total += c.user + c.system
        except psutil.Error: pass
    return total
SAMPLES = []; STALL = [0.0]; CHATPID = [None]; DONE = threading.Event()
def tick():
    while not DONE.is_set():
        s = time.perf_counter(); time.sleep(0.005); STALL[0] = max(STALL[0], time.perf_counter() - s - 0.005)
def sample():
    while not DONE.is_set():
        rss = ME.memory_info().rss; c = ME.cpu_times(); cpu = c.user + c.system
        for p in ME.children(recursive=True):
            try:
                if p.pid == CHATPID[0]: continue
                rss += p.memory_info().rss; c = p.cpu_times(); cpu += c.user + c.system
            except psutil.Error: pass
        SAMPLES.append((now(), rss >> 20, round(cpu, 2), round(STALL[0], 3))); STALL[0] = 0.0; DONE.wait(0.25)
paras = []
for m in "abc argparse array ast asyncio base64 bisect calendar cmd codecs collections configparser contextlib copy csv dataclasses datetime decimal difflib dis doctest email enum fileinput fractions functools gettext glob gzip hashlib heapq hmac html http imaplib inspect io ipaddress json keyword linecache locale logging mailbox mimetypes numbers operator optparse os pathlib pdb pickle pkgutil platform plistlib poplib pprint profile queue random re runpy sched secrets select shelve shlex shutil signal smtplib socket sqlite3 ssl statistics string struct subprocess symtable tarfile tempfile textwrap threading timeit tokenize trace traceback types typing unittest urllib uuid warnings wave weakref xmlrpc zipapp zipfile".split():
    try: mod = importlib.import_module(m)
    except Exception: continue
    for o in [mod, *[v for k, v in sorted(vars(mod).items()) if not k.startswith("_") and callable(v) and getattr(v, "__module__", "") == m][:12]]:
        for q in (inspect.getdoc(o) or "").split("\n\n"):
            q = " ".join(q.split())
            if 120 < len(q) < 600: paras.append(q)
paras = sorted(set(paras))
def words(rng, chars):
    out, n = [], 0
    while n < chars: p = f"({rng.randrange(1000, 9999)}) " + rng.choice(paras); out.append(p); n += len(p) + 1
    return "\n".join(out)[:chars]
SAMPLE = dict(temperature=0.7)
POST = [None]
def load(ctx, cpu):
    if not a.gguf:
        import jinja2
        from tokenizers import Tokenizer
        T = Tokenizer.from_file(a.tok + "/tokenizer.json"); B = L_.LlamaCppBackend; b = B.__new__(B)
        b._process, b._healthy, b._port, b._api_key, b._effective_context_length = object(), True, 48847, None, ctx
        b._supports_reasoning = b._reasoning_always_on = b._supports_preserve_thinking = False
        b._reasoning_style, b._chat_template, b._supports_tools = "enable_thinking", open(a.tok + "/chat_template.jinja").read(), True
        B.supports_tools = property(lambda self: True)
        b._crash_reload_done = threading.Event(); b._crash_reload_done.set()
        size = lambda ms: sum(len(T.encode(str(m.get("content")), add_special_tokens=False).ids) + 6 for m in ms) + 4
        b._count_prompt = lambda messages, *x, **k: size(messages); b.count_chat_tokens = lambda messages, *x, **k: size(messages); b._maybe_recover_from_mtp_crash = lambda *x, **k: False; b._llama_post_json = lambda *x, **k: None
        sse = lambda d, fin=None: "data: " + json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": fin}]}) + "\n"
        @contextlib.contextmanager
        def stream(_c, _u, payload, _e, *x, **k):
            POST[0] = time.perf_counter(); yield type("R", (), {"status_code": 200, "close": lambda s: None, "chunks": [sse({"content": "The text describes several unrelated parts of a library."}), sse({}, "stop"), "data: [DONE]\n"]})()
        b._stream_with_retry = stream; b._iter_text_cancellable = lambda r, _e, first_token_deadline=None: iter(r.chunks); return b
    from routes.inference import get_llama_cpp_backend
    from core.inference.llama_cpp import GgufLoadIntent
    from compact_model_eval import page_sampling
    SAMPLE.clear(); SAMPLE.update(page_sampling(a.repo)); b = get_llama_cpp_backend()
    if not b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=a.gguf, n_ctx=ctx, disable_vision=True, n_parallel=1, **(dict(gpu_memory_mode="manual", gpu_layers=0) if cpu else {}))): raise SystemExit("FATAL: model did not load")
    CHATPID[0] = getattr(b._process, "pid", None); real = b._stream_with_retry if not hasattr(b, "_plain_stream") else b._plain_stream; b._plain_stream = real
    def spy(*x, **k): POST[0] = time.perf_counter(); return real(*x, **k)
    b._stream_with_retry = spy
    print("STARTUP the app imports none of these by default; after the load:", {m: m in sys.modules for m in ("torch", "transformers", "sentence_transformers")}, flush=True)
    print("LOADED", ctx, "effective", b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), "cpu asked", cpu, flush=True); return b
def chat(b, c, k):
    ctx = b._effective_context_length; line = ctx - max(1, ctx // 4); rng = random.Random(f"{c['seed']}/{ctx}"); tid = f"c{k}-{c['seed']}"; msgs, saved = [], [0]
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
    def save():
        for i in range(saved[0], len(msgs)): studio_db.upsert_chat_message({"id": f"{tid}-{i}", "threadId": tid, "role": msgs[i]["role"], "content": [{"type": "text", "text": msgs[i]["content"]}], "createdAt": i + 2})
        saved[0] = len(msgs)
    tools = {}
    if not c.get("plain"):
        from core.inference import tools as T_
        tools = dict(tools=[T_.WEB_SEARCH_TOOL, T_.SEARCH_CONVERSATION_TOOL], session_id=tid, permission_mode="off", max_tool_iterations=5)
    turn = 1500 if ctx <= 8192 else 4000
    count = lambda ms: b.count_chat_tokens(ms, None, tools.get("tools"))
    while not msgs or count(msgs) < 0.70 * line: msgs += [{"role": "user", "content": f"What do you make of these notes? {words(rng, turn // 3)}"}, {"role": "assistant", "content": words(rng, turn - turn // 3)}]
    asks = c.get("shares") or [0.81, 0.90] + ([1.06] if c["kind"] == "first" else []); out = []; cpu0, wall0, log0 = used_cpu(), now(), len(LOG)
    for i, share in enumerate(asks):
        text = "Without using any tool, say in one short sentence what these notes are about.\n"; body = words(rng, 60000); low, high = 50, len(body)
        while high - low > 60:
            mid = (low + high) // 2; low, high = (mid, high) if count([*msgs, {"role": "user", "content": text + body[:mid]}]) <= share * line else (low, mid)
        msgs.append({"role": "user", "content": text + body[:low]}); save(); tokens = count(msgs); at = now(); before = len(LOG); POST[0] = None; first = post = None; answer = ""; used, timing, cut = {}, {}, []
        t0 = time.perf_counter()
        gen = (b.generate_chat_completion_with_tools if tools else b.generate_chat_completion)(messages=[dict(m) for m in msgs], thread_id=tid, context_overflow="truncate_oldest", context_policy=c.get("policy", "checkpoint"), enable_thinking=False, **SAMPLE, **tools)
        for e in gen:
            got = e if isinstance(e, str) else (e.get("text") or "") if e.get("type") == "content" else ""
            if got and first is None: first = time.perf_counter() - t0; post = POST[0] and POST[0] - t0
            if got: answer = got
            elif isinstance(e, dict) and e.get("type") == "metadata": timing = e.get("timings") or {}
            elif isinstance(e, dict) and e.get("type") == "context_truncated": cut.append([bool(e.get("checkpoint_started")), e.get("prompt_tokens_before"), e.get("prompt_tokens_after"), e.get("archived_messages")])
        end = now(); mine = [x for x in LOG[before:] if x[0] <= at + (post or 1e9)]
        own = [x for x in mine if x[1] == "encode" and x[2] != "archive-prewarm"]; texts = [t for x in own for t in x[5]]
        where = [next((j for j, m in enumerate(msgs) if t in m["content"]), None) for t in texts]
        out.append(dict(at=at, share=round(tokens / line, 3), tokens=tokens, first=first and round(first, 3), post=post and round(post, 3), total=round(end - at, 2), cut=cut, prompt_n=timing.get("prompt_n"), cache_n=timing.get("cache_n"), prompt_ms=timing.get("prompt_ms"), embedded_in_front=len(texts), embed_s=round(sum(x[4] for x in own), 3), of_messages=sorted({w for w in where if w is not None}), unknown=sum(w is None for w in where), n_messages=len(msgs), log=[x[:5] for x in mine], stall=max([s[3] for s in SAMPLES if at <= s[0] <= at + (first or 0) + 0.3] or [0]), answer=answer[:80]))
        msgs.append({"role": "assistant", "content": answer or "Noted."}); save(); wait = c["pause"] if c["kind"] == "first" else c["gap"]
        if i < len(asks) - 1 and wait:
            time.sleep(wait); S = [s for s in SAMPLES if s[0] >= end]; bg = [x for x in LOG if x[0] >= end]
            out[-1]["pause"] = dict(s=wait, rss_start=S[0][1] if S else None, rss_max=max([s[1] for s in S] or [0]), rss_end=S[-1][1] if S else None, cpu_s=round(S[-1][2] - S[0][2], 2) if S else None, stall=max([s[3] for s in S] or [0]), log=[[round(x[0] - end, 2), *x[1:5]] for x in bg])
    worker = CA._prewarm_worker
    if worker is not None: worker.join(60)
    CA._noted_branches.clear(); E_ = [x for x in LOG[log0:] if x[1] == "encode"]
    whole = dict(cpu_s=round(used_cpu() - cpu0, 1), s=round(now() - wall0, 1), chunks=sum(x[3] for x in E_), embed_cpu_s=round(sum(x[6] for x in E_), 1), embed_s=round(sum(x[4] for x in E_), 1), batches=[x[3:5] for x in E_])
    print("ROWA " + json.dumps(dict(label=a.label, ctx=ctx, whole=whole, **{x: v for x, v in c.items() if x != "ctx"}, load=os.getloadavg()[0], embedder=EM.backend_is_loaded(RC.effective_embedding_model()) if hasattr(EM, "backend_is_loaded") else None, device=RC.embed_device_preference(), asks=out)), flush=True)
if a.gguf: from pin import pin_llama_cpp; print("LLAMA_CPP", pin_llama_cpp(), flush=True)
chats = json.loads(a.chats)
if chats and chats[0].get("micro"):  # one batch of real chunks by its size, in the app's own call
    rng = random.Random(5); EM.encode(["warm up"]); import torch
    for n in map(int, os.environ.get('SIZES', '1,2,4,8,16,64').split(',')):
        t = []
        for k in range(int(os.environ.get('TIMES', 6))): x = [words(rng, 1000) for _ in range(n)]; s = time.perf_counter(); c = time.process_time(); enc(x, normalize=True); t.append((round(time.perf_counter() - s, 3), round(time.process_time() - c, 2)))
        print("MICRO", a.label, type(EM._backend).__name__, "torch threads", torch.get_num_threads(), "batch", n, "s", sorted(v[0] for v in t)[len(t) // 2], "cpu s", sorted(v[1] for v in t)[len(t) // 2], "all", [v[0] for v in t], flush=True)
    os._exit(0)
threading.Thread(target=tick, daemon=True).start(); threading.Thread(target=sample, daemon=True).start()
if chats[0]["embed"] == "warm": s = now(); EM.encode(["warm up"]); print("WARM", round(now() - s, 2), type(EM._backend).__name__, flush=True)
b, key = None, None
for k, c in enumerate(chats):
    if key != (c["ctx"], c.get("cpu")): b = load(c["ctx"], c.get("cpu")); key = (c["ctx"], c.get("cpu"))
    chat(b, c, k)
DONE.set()
if a.gguf: b.unload_model()
os._exit(0)
