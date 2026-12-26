import pytest, sys
sys.path.insert(0, "tests")
import test_llama_cpp_tool_loop as t

patch, sent = pytest.MonkeyPatch(), []
search = ("web_search", {"query": "how to read logs"})
replies = [[search, search], [search], [("terminal", {"command": "cat 1.log"})]]  # a doubled call, one repeat, then the next step
streams = [[*(t._tool_call_sse(*call, f"c{n}{i}", i) for i, call in enumerate(reply)), t._done()] for n, reply in enumerate(replies)]
backend = t._make_backend(patch, [*streams, [t._sse({"content": "Answer."}), t._done()]], sent)
backend.count_chat_tokens = lambda *a, **k: 100
ran = t._record_tool_calls(patch, "result")
tools = [{"type": "function", "function": {"name": name}} for name in ("web_search", "terminal")]
t._run_tool_loop(backend, [{"role": "user", "content": "go"}], tools, max_tool_iterations=99)
print("ran:", [name for name, _ in ran], "| tools offered in each request:", [len(p.get("tools") or []) for p in sent])
