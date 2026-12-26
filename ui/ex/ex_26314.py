import sys, pytest
sys.path.insert(0, "tests")
import test_llama_cpp_tool_loop as t
from core.inference.turn_record import TurnRecord

patch, notes, begin, counts = pytest.MonkeyPatch(), [], TurnRecord.open, []
patch.setattr(TurnRecord, "open", lambda *a, **k: notes.append(1) or begin(*a, **k))
t.llama_cpp._can_reset_epoch, t.llama_cpp._archive_is_degraded = lambda *a, **k: True, lambda: False  # as in a saved chat
calls = [[t._tool_call_sse("terminal", {"command": f"cat {n}"}, f"c{n}"), t._done()] for n in range(150)]
backend = t._make_backend(patch, [*calls, [t._sse({"content": "Done."}), t._done()]], [])
backend._effective_context_length = 32768
backend.count_chat_tokens = lambda messages, *a, **k: counts.append(1) or sum(len(str(m)) for m in messages) // 4
ran = t._record_tool_calls(patch, lambda name: "".join(f"File {len(ran)}, line {n}: all fine here.\n" for n in range(60)))
t._run_tool_loop(backend, [{"role": "user", "content": "Go."}], [{"type": "function", "function": {"name": "terminal"}}], max_tool_iterations=200, context_overflow="truncate_oldest", thread_id="t")
print(f"{len(ran)} calls: notes worked out {len(notes)} times, {len(counts)} token counts")
