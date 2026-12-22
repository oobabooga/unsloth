"""Scripted decoder, real tool loop: what happens when the window cuts each part of a reply.
usage: boundary_matrix.py BACKEND_DIR [case ...]"""
import json, os, sys, logging
B = sys.argv[1]; only = sys.argv[2:]
os.chdir(B); sys.path[:0] = [B, os.path.join(B, "tests")]
import pytest
import tests.test_llama_cpp_tool_loop as T
from core.inference import llama_cpp
from core.rag import conversation_archive
logging.disable(logging.CRITICAL)
CTX = 4096
TOOLS = [{"type": "function", "function": {"name": n, "description": n, "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in p}, "required": list(p)}}}
         for n, p in (("web_search", ("query",)), ("terminal", ("command",)), ("python", ("code",)), ("edit_file", ("path", "content")))]
think = lambda n, tag="T": [T._sse({"reasoning_content": f"{tag} reasoning step. " * n}), T._finish("length"), T._done()]
def call(name, args, cid, finish="tool_calls", cut=None):
    raw = json.dumps(args); raw = raw[:cut] if cut else raw
    return [T._tool_call_opening(0, cid, name, raw), T._finish(finish), T._done()]
say = lambda text, finish="stop": [T._sse({"content": text}), T._finish(finish), T._done()]
big = "x = compute_step(12345)\n" * 300
CASES = {
 # name: (streams, thread, tool result, kwargs)
 "1a thought cut, saved chat, no tool yet": ([think(900), say("ANSWER")], True, "ok", {}),
 "1b thought cut, temporary chat": ([think(900), say("ANSWER")], False, "ok", {}),
 "1c thought cut after a tool, saved chat": ([call("web_search", {"query": "a"}, "c1"), think(700), say("ANSWER")], True, "ok", {}),
 "1d thought cut 4 times in a row after a tool, saved": ([call("web_search", {"query": "a"}, "c1"), *[think(600, f"T{i}") for i in range(4)], say("ANSWER")], True, "ok", {}),
 "1e thought cut 4 times in a row, temporary": ([*[think(600, f"T{i}") for i in range(4)], say("ANSWER")], False, "ok", {}),
 "2a tool call cut once, saved chat": ([call("terminal", {"command": big}, "c1", "length", 5000), call("terminal", {"command": "ls"}, "c2"), say("ANSWER")], True, "ok", {}),
 "2b tool call cut twice in a row, saved": ([call("terminal", {"command": big}, "c1", "length", 5000), call("terminal", {"command": big}, "c2", "length", 5000), say("ANSWER")], True, "ok", {}),
 "2c tool call cut once, temporary chat": ([call("terminal", {"command": big}, "c1", "length", 5000), call("terminal", {"command": "ls"}, "c2"), say("ANSWER")], False, "ok", {}),
 "2d new-file edit cut once, saved chat": ([call("edit_file", {"path": "game.html", "content": big}, "c1", "length", 5000), say("ANSWER")], True, "ok", {}),
 "2e tool call cut, then a good call, then cut again": ([call("terminal", {"command": big}, "c1", "length", 5000), call("terminal", {"command": "ls"}, "c2"), call("terminal", {"command": big}, "c3", "length", 5000), say("ANSWER")], True, "ok", {}),
 "3a answer cut 2 times": ([say("part one " * 200, "length"), say("part two " * 200, "length"), say("END")], True, "ok", {}),
 "3b answer cut 5 times": ([*[say(f"part {i} " * 200, "length") for i in range(5)], say("END")], True, "ok", {}),
 "4 tool result far larger than the window": ([call("terminal", {"command": "cat big"}, "c1"), say("ANSWER")], True, "line of output 123\n" * 4000, {}),
 "5 call whose arguments fill the window": ([call("terminal", {"command": big * 3}, "c1"), say("ANSWER")], True, "ok", {}),
 "7 tool limit reached": ([call("web_search", {"query": f"q{i}"}, f"c{i}") for i in range(3)] + [say("ANSWER")], True, "ok", {"max_tool_iterations": 3}),
}
def run(name):
    streams, saved, result, kw = CASES[name]
    streams = [list(s) for s in streams]; total = len(streams); payloads = []
    with pytest.MonkeyPatch.context() as mp:
        be = T._make_backend(mp, streams, payloads)
        be._supports_reasoning = True; be._effective_context_length = CTX
        mp.setattr(type(be), "supports_tools", property(lambda self: True))
        count = lambda messages, *_a, **_k: sum(20 + (len(str(m.get("content") or "")) + len(json.dumps(m.get("tool_calls") or "")) + len(str(m.get("reasoning_content") or ""))) // 4 for m in messages)
        mp.setattr(be, "count_chat_tokens", count)
        mp.setattr(be, "_llama_post_json", lambda *a, **k: None, raising=False)
        ran = T._record_tool_calls(mp, result)
        mp.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **k: saved)
        mp.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
        mp.setattr(conversation_archive, "enabled", lambda: saved)
        mp.setattr(conversation_archive, "can_archive", lambda *a, **k: saved)
        for f in ("archive_turns", ):
            if hasattr(conversation_archive, f): mp.setattr(conversation_archive, f, lambda *a, **k: None)
        events, err = [], None
        try:
            gen = be.generate_chat_completion_with_tools(messages=[{"role": "user", "content": "Create a Flappy Bird game in HTML and fix bugs."}], tools=TOOLS, context_overflow="truncate_oldest", context_policy="checkpoint", thread_id="th-1" if saved else None, bypass_permissions=True, max_tool_iterations=kw.get("max_tool_iterations", 12), record_cut_thought=True)
            for e in gen: events.append(e)
        except Exception as e: err = f"{type(e).__name__}: {e}"
    text = ""
    for e in events:
        if e.get("type") == "content": text = e["text"] if len(e["text"]) >= len(text) or not text else text + "|" + e["text"]
    statuses = [e["text"] for e in events if e.get("type") == "status" and e.get("text")]
    meta = [e.get("reasoning_checkpoint") for e in events if "reasoning_checkpoint" in e]
    print(f"\n### {name}\nrequests {len(payloads)} of {total} scripted, tools run {len(ran)}, thinking_budget sent {[p.get('thinking_budget_tokens') for p in payloads]}, checkpoint handed to the app {meta}, error {err}")
    for i, p in enumerate(payloads[1:], 2):
        new = p["messages"][-2:]
        print(f"  request {i} ends with:", " || ".join(f"{m['role']}: {str(m.get('content') or m.get('tool_calls'))[:60]!r} ... {str(m.get('content') or '')[-170:]!r}" for m in new))
    print("  statuses:", statuses[:8]); print("  user sees (end):", repr(text[-330:]))
for n in CASES:
    if not only or any(n.startswith(o) for o in only): run(n)
