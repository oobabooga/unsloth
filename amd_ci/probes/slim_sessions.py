"""Replay recorded agent runs through the real tool loop. At each request: are the details the next recorded call needs still in the prompt?
usage: replay2.py --backend B --tok DIR --runs runs.json.gz --ctx 8192 [--only 0:10 | --ids 1,5] [--embed real|stub] [--refs 1] --out out.jsonl"""
import argparse, contextlib, contextvars, copy, functools, gzip, hashlib, json, math, os, re, sys, tempfile, threading, time, traceback
ap = argparse.ArgumentParser()
for k, d in dict(backend=None, tok=None, runs=None, out=None, ctx=8192, only="", ids="", embed="real", refs=0, dump="", loop=1).items(): ap.add_argument("--" + k, default=d, type=type(d) if d is not None else str)
a = ap.parse_args()
os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="replay_", dir=os.environ["P0_TMP"]); sys.path.insert(0, a.backend)
import jinja2
from tokenizers import Tokenizer
T = Tokenizer.from_file(a.tok + "/tokenizer.json"); env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
def boom(m): raise ValueError(m)
env.globals["raise_exception"] = boom
template_text = open(a.tok + "/chat_template.jinja", encoding="utf-8").read(); TPL = env.from_string(template_text)
ids_of = lambda txt: T.encode(txt, add_special_tokens=False).ids
ntok = lambda txt: len(ids_of(txt))
def render(messages, tools=None):
    ms = copy.deepcopy(messages)
    for m in ms:
        for c in m.get("tool_calls") or []:
            f = c["function"]
            if isinstance(f.get("arguments"), str): f["arguments"] = json.loads(f["arguments"] or "{}")
    return TPL.render(messages=ms, tools=tools or None, add_generation_prompt=True, enable_thinking=False)
RE_ID = re.compile(r"[A-Za-z_][\w]*(?:[./\-][\w]+)+|[A-Za-z]+_[\w]+|_\w{4,}|[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+|\b[0-9a-f]{7,40}\b")
def flat(v): return "\n".join(flat(x) for x in (v.values() if isinstance(v, dict) else v)) if isinstance(v, (dict, list)) else str(v)
def needs(name, args):
    ids = {x.strip("./") for x in RE_ID.findall(flat(args)) if len(x) >= 6 and not x.isdigit()}; cmd = str(args.get("command") or "")
    copied = "\n".join(e["old_string"] for e in args.get("edits") or []) if name == "edit_file" else "\n".join(cmd.splitlines()[1:]) if cmd.startswith("edit ") else ""
    return ids, {x.strip() for x in copied.splitlines() if len(x.strip()) >= 16}
def score(name, args, prompt, history, pinned):
    out = {}
    for k, vs in zip(("ids", "lines"), needs(name, args)):
        known = [v for v in vs if v in history and v not in pinned]; out[k] = (sum(v in prompt for v in known), len(known), [v for v in known if v not in prompt][:12])
    return out
from core.inference import tools as T_
from core.inference.llama_cpp import LlamaCppBackend
from core.rag import config, embeddings
from storage import studio_db
if a.embed == "stub":
    config.EMBED_BACKEND = "sentence-transformers"
    def vec(t):
        h = hashlib.sha256(t.encode()).digest(); r = [h[i] / 255 for i in range(32)]; n = math.sqrt(sum(x * x for x in r)); return [x / n for x in r]
    embeddings.encode = lambda texts, **k: [vec(t) for t in texts]; embeddings.dim = lambda model_name=None: 32
    embeddings.max_tokens = lambda model_name=None: None; embeddings.token_counter = lambda model_name=None: ntok
from core.inference import tool_loop_controller as TLC
# Retention is measured on every recorded step: a repeated call of the recorded agent must not end the run.
_init = TLC.ToolLoopController.__init__
@functools.wraps(_init)
def _no_dedupe(self, *x, **k): k["deduplicate_tool_calls"] = False; _init(self, *x, **k)
TLC.ToolLoopController.__init__ = _no_dedupe
byname = {(v.get("function") or {}).get("name"): v for v in vars(T_).values() if isinstance(v, dict) and "function" in v}
OFFER = [copy.deepcopy(x) for x in (T_.TERMINAL_TOOL, T_.EDIT_FILE_TOOL, byname["search_conversation"])]
def tools_for(s): return OFFER + ([copy.deepcopy(T_.WEB_SEARCH_TOOL)] if any(x[1] == "web_search" for t in s["turns"] for x in t["steps"]) else [])
def call(cid, name, args): return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
def exchange(cid, x, cap=None): return [{"role": "assistant", "content": x[0], "tool_calls": [call(cid, x[1], x[2])]}, {"role": "tool", "tool_call_id": cid, "name": x[1], "content": x[3][:cap]}]
RE_FAIL = re.compile(r"^(?:FAILED|ERROR) (\S+)|^((?:[\w.]+)?(?:Error|Exception)\b: ?[^\n]{4,160})|^(\S+:\d+:\d+: error[^\n]{4,120})|\berror\[(E\d+)\]|^FAIL:? (\S+)", re.M)
def newest_failure(told):
    """What failed last and what it said, unless a later run of the same command came out clean."""
    for back, x in enumerate(reversed(told)):
        got = [next(g for g in m.groups() if g) for m in RE_FAIL.finditer(x)]
        if got: return back, list(dict.fromkeys(got))[-3:]
    return None
said = lambda x: "\n".join((x[0], flat(x[2]), x[3]))
def common(p, q):
    n = 0
    for x, y in zip(p, q):
        if x != y: break
        n += 1
    return n
def references(s):
    """The same run under simple methods at the same limit: full (nothing dropped), recent (oldest dropped), excerpt (short calls and short results kept)."""
    P = a.ctx - a.ctx // 4; res = {}; tools = tools_for(s); capped = lambda x: said([*x[:3], x[3][:int(P * 1.6)]])
    for method in ("full", "recent", "excerpt"):
        groups, rows, resets, cut, live, note, prev = [], [], 0, 0, 0, "", []
        for t, turn in enumerate(s["turns"]):
            groups.append(("user", None, [{"role": "user", "content": turn["user"]}])); here = len(groups) - 1
            for i, x in enumerate(turn["steps"]):
                def build(k, extra):
                    ms = [m for j, g in enumerate(groups) if j >= k or j == here for m in g[2]]
                    if extra: ms = [{"role": "user", "content": "Earlier work:\n" + extra}] + ms
                    return [{"role": "system", "content": s["system"]}] + ms
                txt = render(build(cut, note), tools); n = ntok(txt)
                if method != "full" and n > P and len(groups) - cut > 1:
                    resets += 1; k = cut
                    while k < len(groups) - 1:
                        k += 1; parts = []
                        if method == "excerpt":
                            for j in range(live, k):
                                kind, y, ms = groups[j]
                                if j == here: continue
                                parts += [ms[0]["content"][:600]] if kind != "x" else [y[0][:300], f"{y[1]}: {flat(y[2])[:150]}"] + ([y[3]] if len(y[3]) <= 500 else [])
                        extra = "\n".join(parts); txt = render(build(k, extra), tools); n = ntok(txt)
                        if n <= 0.75 * P: break
                    while method == "excerpt" and n > 0.75 * P and parts: parts = parts[max(1, len(parts) // 10):]; extra = "\n".join(parts); txt = render(build(k, extra), tools); n = ntok(txt)
                    live, cut, note = cut, k, extra
                    live = cut
                hist = "\n".join([*(flat([g[2][0].get("content") or ""]) if g[0] != "x" else capped(g[1]) for g in groups[:-1] if g is not groups[here]), *( [capped(groups[-1][1])] if groups[-1][0] == "x" else [])])
                now = ids_of(txt); rows.append(dict(t=t, i=i, tok=n, new=len(now) - common(prev, now), resets=resets, **score(x[1], x[2], txt, hist, s["system"] + turn["user"]))); prev = now
                groups.append(("x", x, exchange(f"call_{t}_{i}", x, int(P * 1.6))))
            if turn["final"]: groups.append(("final", None, [{"role": "assistant", "content": turn["final"]}]))
        res[method] = rows
    return res
def loop(s, tid):
    rows, events, ends, prev = [], [], [], []; tools = tools_for(s); history, told, order = [{"role": "system", "content": s["system"]}], [], 0
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "local-model", "createdAt": 1})
    def store(role, text):
        nonlocal order
        order += 1; studio_db.upsert_chat_message({"id": f"{tid}-{order}", "threadId": tid, "role": role, "content": [{"type": "text", "text": text}], "createdAt": order + 1})
    real = T_.execute_tool; st = {"n": 0, "steps": [], "t": 0}; shown = {}; spill = tempfile.mkdtemp(prefix="spill_", dir=os.environ["P0_TMP"])
    @functools.wraps(real)
    def execute(name, arguments, *x, result_budget_tokens=None, **k):
        if name == "search_conversation": return real(name, arguments, *x, result_budget_tokens=result_budget_tokens, **k)
        i = min(st["n"], len(st["steps"])) - 1
        def cut(): T_._REQUEST_RESULT_BUDGET.set(result_budget_tokens); return T_._truncate(st["steps"][i][3], workdir=spill)
        got = contextvars.copy_context().run(cut); shown[st["t"], i] = got; told[-1] = said([*st["steps"][i][:3], got]); return got
    sse = lambda d, fin=None: "data: " + json.dumps({"choices": [{"index": 0, "delta": d, "finish_reason": fin}]}) + "\n"
    for t, turn in enumerate(s["turns"]):
        steps = turn["steps"]; st.update(n=0, steps=steps, t=t); pinned = s["system"] + turn["user"]; store("user", turn["user"]); history.append({"role": "user", "content": turn["user"]})
        def scripted(payload):
            nonlocal prev
            i = st["n"]; txt = render(payload["messages"], payload.get("tools")); now = ids_of(txt)
            if i >= len(steps) or not payload.get("tools"): return [sse({"content": turn["final"] or "Done."}), sse({}, "stop"), "data: [DONE]\n"]
            x = steps[i]; rows.append(dict(t=t, i=i, tok=len(now), new=len(now) - common(prev, now), **score(x[1], x[2], txt, "\n".join(told), pinned), fail=(lambda f: f and [f[0], sum(v in txt for v in f[1]), len(f[1]), [v for v in f[1] if v not in txt]])(newest_failure(told)))); prev = now
            if a.dump: open(f"{a.dump}.{tid}.{t}.{i}.txt", "w", encoding="utf-8").write(txt)
            st["n"] += 1; told.append(said(x))
            return [sse({"content": x[0]}), sse({"tool_calls": [{"index": 0, **call(f"call_{t}_{i}", x[1], x[2])}]}), sse({}, "tool_calls"), "data: [DONE]\n"]
        b = LlamaCppBackend.__new__(LlamaCppBackend)
        b._process, b._healthy, b._port, b._api_key, b._effective_context_length = object(), True, 48847, None, a.ctx
        b._supports_reasoning = b._reasoning_always_on = b._supports_preserve_thinking = False
        b._reasoning_style, b._chat_template, b._supports_tools = "enable_thinking", template_text, True
        type(b).supports_tools = property(lambda self: True); b._crash_reload_done = threading.Event(); b._crash_reload_done.set()
        @contextlib.contextmanager
        def stream(_c, _u, payload, _e, headers=None, first_token_deadline=None): yield type("R", (), {"status_code": 200, "chunks": scripted(copy.deepcopy(payload)), "close": lambda s: None})()
        def it(r, _e, first_token_deadline=None): yield from r.chunks
        b._stream_with_retry, b._iter_text_cancellable = stream, it; b._maybe_recover_from_mtp_crash = lambda *x, **k: False
        b.count_chat_tokens = lambda messages, system=None, tools=None, *x, **k: ntok(render(messages, tools))
        T_.execute_tool = execute; end = ""
        try:
            for e in b.generate_chat_completion_with_tools(messages=copy.deepcopy(history), tools=tools, thread_id=tid, session_id=tid, max_tool_iterations=1000, context_overflow="truncate_oldest", context_policy="checkpoint", permission_mode="off", bypass_permissions=True):
                if e.get("type") == "context_truncated": events.append([t, st["n"], bool(e.get("checkpoint_started")), e.get("prompt_tokens_after")])
                if e.get("type") == "content": end = e["text"][-300:]
        finally: T_.execute_tool = real
        if st["n"] < len(steps): ends.append([t, st["n"], len(steps), end])
        for i, x in enumerate(steps): history += exchange(f"call_{t}_{i}", [*x[:3], shown.get((t, i), x[3][:int(a.ctx * 0.75 * 1.6)])])
        told[:] = [q for q in told]; missing = steps[st["n"]:]; told += [said(x) for x in missing]
        history.append({"role": "assistant", "content": turn["final"] or "Done."}); store("assistant", turn["final"] or "Done."); told += [turn["user"], turn["final"]]
    return rows, events, ends
def clip(v, chars): return {k: clip(x, chars) for k, x in v.items()} if isinstance(v, dict) else [clip(x, chars) for x in v] if isinstance(v, list) else v[:chars] if isinstance(v, str) else v
def possible(s):
    """What a model could have written in this window: at most three quarters of the reply room per message or call."""
    room = int(a.ctx // 4 * 0.75 * 3)
    for t in s["turns"]:
        t["user"], t["final"] = t["user"][: 2 * room], t["final"][:room]
        for x in t["steps"]:
            x[0] = x[0][:room]
            if len(json.dumps(x[2])) > room: x[2] = clip(x[2], max(200, int(room * 0.8 / max(1, 2 * len(x[2].get("edits") or [1])))))
    return s
import lzma
R = json.load((lzma if a.runs.endswith(".xz") else gzip).open(a.runs, "rt")); lo, hi = (a.only.split(":") + [""])[:2] if a.only else ("0", ""); todo = [int(x) for x in a.ids.split(",")] if a.ids else list(range(int(lo or 0), min(len(R), int(hi)) if hi else len(R)))
with open(a.out, "a") as f:
    for k in todo:
        if R[k] is None: continue
        s = possible(R[k]); t0 = time.time(); rows, events, ends, err = [], [], [], ""
        if a.loop:
            try: rows, events, ends = loop(s, f"replay{k}")
            except Exception: err = traceback.format_exc()[-1200:]
        total = sum(len(t["steps"]) for t in s["turns"]); rec = dict(k=k, id=s["id"], set=s["set"], ctx=a.ctx, steps=total, served=len(rows), rows=rows, events=events, ends=ends, err=err, secs=time.time() - t0)
        if a.refs: rec["refs"] = references(s)
        f.write(json.dumps(rec) + "\n"); f.flush(); g = lambda rs, w: "%d/%d" % (sum(r[w][0] for r in rs), sum(r[w][1] for r in rs))
        print(k, s["set"], s["id"][:40], "served", len(rows), "of", total, "resets", sum(x[2] for x in events), "ids", g(rows, "ids"), "lines", g(rows, "lines"), "new tokens", sum(r["new"] for r in rows), {m: g(r, "ids") + " " + g(r, "lines") for m, r in rec.get("refs", {}).items()}, f"{rec['secs']:.0f}s", err[-400:], ends[:2], flush=True)
