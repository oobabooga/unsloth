"""fuzz.py WORKTREE OUT.jsonl N [START] [KIND]: scripted llama-server, random cut replies; records every request and event."""
import contextlib, copy, json, os, random, sys, tempfile
wt, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); start = int(sys.argv[4]) if len(sys.argv) > 4 else 0; only = sys.argv[5] if len(sys.argv) > 5 else ""
root = os.path.abspath(wt) + "/studio/backend"; sys.path[:0] = [root, root + "/tests"]; os.chdir(root)
import pytest, logging
from core.inference import llama_cpp, tools
assert llama_cpp.__file__.startswith(root), llama_cpp.__file__
from core.rag import conversation_archive
from test_length_truncated_reasoning_continuation import _make_backend, _sse, _finish, _usage, _done
logging.disable(logging.CRITICAL)

def count(messages, _s=None, tools=None, **_k): return len(json.dumps([messages, tools], ensure_ascii=False)) // 4

class Server:
    def __init__(self, rng, window, plans, notes_fail, resend):
        self.rng, self.window, self.plans, self.notes_fail = rng, window, plans, notes_fail
        self.payloads, self.at, self.left, self.k = [], 0, None, 0
    raw = None
    def piece(self, name, text):
        yield _sse({"tool_calls": [{"index": 0, "id": f"srv{len(self.payloads)}", "type": "function", "function": {"name": name, "arguments": ""}}]})
        while text: size = self.rng.choice((40, 700, 5000)); yield _sse({"tool_calls": [{"index": 0, "function": {"arguments": text[:size]}}]}); text = text[size:]
    def long_call(self, call, chars, used, last, start=0):
        raw, name = call["raw"], call["name"]; now = raw[start : start + max(8, chars)]; end = start + len(now); odd = call["odd"] if start else ""
        if odd == "copy":
            now = now[: len(now) // 2]; now = now[: now.rfind("\\n") + 2 if "\\n" in now else 0]; end = start + len(now); call["odd"] = ""
            now += "def f_1(a):  […6 lines…]\\ndef f_2(a):  […9 lines…]\\n"
        done = end == len(raw) and not odd; self.raw = None if done else (call, end)
        yield from self.piece(name, now); yield _finish("tool_calls" if done else "length"); yield _usage((used + len(now)) // 4 + 5); yield _done()
    def go_on(self, payload, room):
        call, cut = self.raw; self.raw = None; last = payload["messages"][-1]; shown = str(last.get("content") or last.get("reasoning_content") or ""); odd = call["odd"]
        if not (payload.get("continue_final_message") and "<tool_call>" in shown): return None
        if odd == "refused": raise RuntimeError("llama-server returned 400: no such grammar")
        if odd == "rejected": return iter([f'data: {json.dumps({"error": {"code": 500, "message": "The model produced output that does not match the expected peg format", "type": "server_error"}})}\n'])
        if odd == "stops": return iter([_sse({"content": "Fine."}), _finish("stop"), _usage(9), _done()])
        start = next((i for i in range(min(len(call["raw"]), cut + 10), 0, -1) if call["raw"][:i].endswith(shown[-40:])), None)
        if start is None: return iter([_sse({"content": "LOST " + shown[-80:]}), _finish("stop"), _usage(9), _done()])
        return self.long_call(call, 4 * room, 0, last, start)
    def reply(self, payload):
        self.payloads.append(copy.deepcopy(payload)); self.events.append({"type": "_request", "n": len(self.payloads) - 1}); room = self.window - count(payload["messages"], None, payload.get("tools"))
        if room <= 0: raise RuntimeError("llama-server returned 400: exceed_context_size_error")
        room = min(room, payload.get("max_tokens") or room); last = payload["messages"][-1]
        if last["role"] == "assistant" and "The context is almost full" in str(last.get("content")):
            self.k += 1
            if self.notes_fail and self.k % self.notes_fail == 0: raise RuntimeError("llama-server returned 500")
            text = "".join(f"Fact {self.k}.{i} is {i * 37 + self.k}. " for i in range(self.rng.randint(0, 80)))[: 4 * room]
            yield from ([_sse({"content": text[:50]}), _sse({"content": text[50:]})] if text else [])
            yield _finish("stop"); yield _usage(len(text) // 4 + 1); yield _done(); return
        if self.raw is not None:
            more = self.go_on(payload, room)
            if more is not None: yield from more; return
        if self.left is None:
            plan = self.plans[self.at] if self.at < len(self.plans) else {"thought": "", "said": "All done.", "call": None}
            self.at += 1; self.left = dict(plan)
        budget = payload.get("thinking_budget_tokens"); chars = 4 * room; used = 0; left = self.left
        for key, field in (("thought", "reasoning_content"), ("said", "content")):
            limit = min(chars, 4 * budget) if key == "thought" and budget is not None else chars
            text, rest = left[key][:limit], left[key][limit:]
            while text:
                size = self.rng.choice((300, 3000, 9000)); yield _sse({field: text[:size]}); used += len(text[:size]); text = text[size:]
            chars -= len(left[key]) - len(rest); left[key] = "" if key == "thought" and budget is not None and chars > 0 else rest
            if chars <= 0: break
        if chars <= 0 and (left["thought"] or left["said"] or left["call"]):
            yield _finish("length"); yield _usage(used // 4 + 1); yield _done(); return
        call, self.left = left["call"], None
        if isinstance(call, dict): yield from self.long_call(call, chars, used, last); return
        if call: yield _sse({"tool_calls": [{"index": 0, "id": f"c{self.at}", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": call})}}]})
        yield _finish("tool_calls" if call else "stop"); yield _usage(used // 4 + 9); yield _done()

def text(rng, tag, tokens, dull):
    line = (lambda i: "Wait, I should check this once more.\n") if dull else (lambda i: f"{tag} step {i} gives {i * 7919 % 100003} and so on.\n")
    s, i = "", 0
    while len(s) < 4 * tokens: s += line(i); i += 1
    return s[: 4 * tokens]

CALLS = os.environ.get("CALLS")
def module(rng, tag, n):
    out = [rng.choice(("import re\n", "cat > a.py <<'EOF'\nimport os\n", ""))]
    for i in range(n): out.append(f"def {tag}_{i}(value: int) -> int:\n" + "".join(f"    value = value + {i} * {k}  # é line \"{k}\"\n" for k in range(rng.randint(1, 14))) + "    return value\n" + "\n" * rng.randint(0, 3))
    return "".join(out)
def big_call(rng, p, window):
    body = module(rng, "f", rng.choice((3, 20, 60))); body = body[: rng.randint(200, 12 * window)]; odd = rng.choice(("", "", "", "", "copy", "refused", "rejected", "stops")); k = rng.random()
    if k < .15: body = body + "\n" + body + "\n" + body
    elif k < .22: body = body[:200] + "\n" + "    beep('x', event.touches[0], 12)\n    jump(y)\n" * 400
    name = rng.choice(("terminal", "python", "edit_file")); args = {"terminal": {"command": body}, "python": {"code": body}, "edit_file": rng.choice(({"path": "a.py", "edits": [{"old_string": "", "new_string": body}]}, {"edits": [{"old_string": "", "new_string": body}], "path": "a.py"}, {"path": "a.py", "edits": [{"old_string": body[:900], "new_string": body}]}))}[name]
    return {"name": name, "raw": json.dumps(args, ensure_ascii=False), "odd": odd}
def template(path, body, **_k):
    if path != "/apply-template": return {}
    _q, *reply = body["messages"]; ask = "<|user|>x<|end|><|assistant|>"
    if not reply: return {"prompt": ask}
    calls = "".join('\n<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>' % (c["function"]["name"], json.dumps(json.loads(c["function"]["arguments"]), ensure_ascii=False)) for c in reply[0].get("tool_calls") or ())
    return {"prompt": ask + reply[0]["content"] + calls + "<|end|><|tool|>ok<|end|>" * (len(reply) - 1)}

def one(seed):
    rng = random.Random(seed); window = rng.choice((4096, 4096, 8192, 16384)); path = only or rng.choice(("plain", "loop", "final", "loop"))
    plans = []
    for p in range(rng.randint(1, 6) if path == "loop" else 1):
        big = lambda: rng.choice((0, rng.randint(1, 300), rng.randint(300, window), rng.randint(window // 2, 4 * window), rng.randint(window, 45000) if rng.random() < .15 else 40))
        dull = rng.random() < .08; call = path == "loop" and rng.random() < .75
        plans.append({"thought": text(rng, f"T{p}", big(), dull), "said": text(rng, f"A{p}", big() if not call else rng.choice((0, 20)), dull), "call": (big_call(rng, p, window) if CALLS and rng.random() < .6 else f"cat {p}") if call else None})
    saved, cap = rng.random() < .5, rng.choice((None, None, None, window // 2, window - 500, 3 * window, 600))
    resumes, close = rng.random() < .9, rng.random() < .8
    history = [{"role": "user", "content": "Question. " + text(rng, "Q", rng.randint(5, window // 6), False)}]
    for h in range(rng.choice((0, 0, 2, 5))):
        history += [{"role": "assistant", "content": text(rng, f"H{h}", rng.randint(5, window // 6), False)}, {"role": "user", "content": f"And {h}? " + text(rng, "Q", rng.randint(5, 100), False)}]
    more = {}
    if path != "loop" and rng.random() < .2:
        begun = text(rng, "B", rng.randint(20, window // 4), False); more["continue_final_message"] = True
        history.append({"role": "assistant", "content": begun} if rng.random() < .5 else {"role": "assistant", "content": "", "reasoning_content": begun})
    if rng.random() < .2: more["thinking_budget_tokens"] = rng.randint(100, window)
    if rng.random() < .3: more["compaction_percent"] = rng.choice((50, 70, 85))
    server = Server(rng, window, plans, rng.choice((0, 0, 1, 3)), 0); results = random.Random(seed + 1)
    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as tmp:
        backend = _make_backend(mp, [], []); backend._effective_context_length = window
        @contextlib.contextmanager
        def stream(_c, _u, payload, _e, headers=None, first_token_deadline=None):
            it = server.reply(payload); first = next(it)
            yield type("R", (), {"status_code": 200, "chunks": iter([first, *it])})()
        mp.setattr(backend, "_stream_with_retry", stream); mp.setattr(backend, "count_chat_tokens", count)
        mp.setattr(backend, "_resumes_thoughts", resumes, raising=False); mp.setattr(backend, "_thought_close", lambda: "\n</think>\n\n" if close else "", raising=False)
        mp.setattr(backend, "_llama_post_json", template, raising=False)
        mp.setattr(tools, "_get_workdir", lambda *_: tmp); mp.setattr(tools, "execute_tool", lambda name, arguments, **_: text(results, "R" + (arguments.get("command") or "xxxxx")[4:9], results.choice((3, 200, window // 5, window // 3)), False))
        mp.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: saved); mp.setattr(conversation_archive, "enabled", lambda: False)
        mp.setattr(llama_cpp, "_keeps_compaction_boundary", lambda t: saved)
        kw = dict(messages=history, context_overflow="truncate_oldest", thread_id="t" if saved else None, max_tokens=cap, **more); events, error = [], None; server.events = events
        try:
            if path == "plain": gen = backend.generate_chat_completion(**kw)
            else: gen = backend.generate_chat_completion_with_tools(tools=[tools.TERMINAL_TOOL, *([tools.PYTHON_TOOL, tools.EDIT_FILE_TOOL] if CALLS else [])] if path == "loop" else [], session_id="s", permission_mode="off", sandbox_level="low", max_tool_iterations=8, **kw)
            for e in gen:
                kind = "text" if isinstance(e, str) else "content" if e.get("type") == "content" and path == "final" else None
                if events and kind and kind == ("text" if isinstance(events[-1], str) else "content" if events[-1].get("type") == "content" and path == "final" else None): events[-1] = copy.deepcopy(e)
                else: events.append(copy.deepcopy(e))
        except Exception as exc: error = f"{type(exc).__name__}: {exc}"[:300]
    return {"seed": seed, "path": path, "window": window, "resumes": resumes, "saved": saved, "cap": cap, "payloads": server.payloads, "events": events, "error": error}

import re
with open(out, "w") as f:
    for seed in range(start, start + n):
        s = json.dumps(one(seed), ensure_ascii=False, sort_keys=True)
        s = re.sub(r'"(duration_ms|elapsed_ms|duration|seconds|started_at|at_ms|reasoning_ms)": [\d.]+', r'"\1": 0', re.sub(r"/tmp/tmp\w+", "/tmp/X", s)); f.write(s + "\n"); f.flush()
