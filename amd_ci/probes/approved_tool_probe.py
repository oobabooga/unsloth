#!/usr/bin/env python3
"""Approves terminal calls at once in a 79% full chat while another thread embeds text, with the real embedder and the real tool."""
import argparse, json, os, signal, subprocess, sys, tempfile, time
from pathlib import Path

CHILD = r'''
import faulthandler, functools, json, os, sys, threading, time, traceback
out, root, calls = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path[:0] = [root, root + "/tests"]
log = open(out, "a", buffering=1)
say = lambda **k: log.write(json.dumps(k) + "\n")
faulthandler.dump_traceback_later(int(sys.argv[4]) - 5, file=open(out + ".stacks", "w"))
forks = [0]; os.register_at_fork(before=lambda: forks.__setitem__(0, forks[0] + 1))
import pytest, torch
from core.inference import llama_cpp, tools as T
from core.rag import conversation_archive as A, embeddings as E
from state import tool_approvals as S
from test_no_progress_tool_results import _WEB_SEARCH_TOOL, _done, _make_backend, _sse
try: auto = E._resolve_auto()
except Exception as e: auto = repr(e)
os.environ["RAG_EMBED_BACKEND"] = "sentence-transformers"
from core.rag import config; config.EMBED_BACKEND = "sentence-transformers"
E.encode(["x"], normalize=True)
blas = [l.split("/")[-1].strip() for l in open("/proc/self/maps") if "openblas" in l.lower() or "mkl" in l.lower()]
say(kind="setup", tree=llama_cpp.__file__, torch=torch.__version__, hip=getattr(torch.version, "hip", None), auto=auto, device=str(getattr(E._model, "device", None)), blas=sorted(set(blas)), archive=bool(A.enabled()))
mp = pytest.MonkeyPatch()
mp.setattr(llama_cpp, "_can_reset_epoch", lambda *a, **k: True)
mp.setattr(llama_cpp, "_archive_and_recall", lambda messages, *a, **k: dict(conversation=messages, counts={}, recalled=False))
ran = []; real = T.execute_tool
@functools.wraps(real)
def ex(*a, **k):
    ran.append(time.monotonic()); return real(*a, **k)
mp.setattr(T, "execute_tool", ex)
tool = {**_WEB_SEARCH_TOOL, "function": {**_WEB_SEARCH_TOOL["function"], "name": "terminal", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}
encodes = [0]
slowest = [0.0]
def index():
    while True:
        b = time.monotonic(); E.encode(["the quick brown fox jumps over the lazy dog " * 40] * 4, normalize=True); encodes[0] += 1
        slowest[0] = max(slowest[0], time.monotonic() - b); time.sleep(0.05)   # leaves the embedder lock free between batches, so a waiting check is never starved
def beat():
    while True: say(kind="beat", t=round(time.monotonic(), 1), encodes=encodes[0], forks=forks[0], slowest=round(slowest[0], 2)); time.sleep(1)
threading.Thread(target=index, daemon=True).start(); threading.Thread(target=beat, daemon=True).start()
while encodes[0] < 3: time.sleep(0.05)
for n in range(calls):
    call = {"index": 0, "id": f"c{n}", "function": {"name": "terminal", "arguments": json.dumps({"command": f"echo hi {n}"})}}
    be = _make_backend(mp, [[_sse({"tool_calls": [call]}), _done()], [_sse({"content": "Done."}), _done()]], [])
    be._effective_context_length = 8192
    mp.setattr(be, "count_chat_tokens", lambda *a, **k: 6500)
    ran.clear(); at = [None]; result = None
    for e in be.generate_chat_completion_with_tools(messages=[{"role": "user", "content": "w " * 6000}, {"role": "assistant", "content": "ok"}, {"role": "user", "content": "run it"}], tools=[tool], max_tool_iterations=3, max_tokens=1024, context_overflow="truncate_oldest", session_id="s", thread_id="t1", confirm_tool_calls=True, permission_mode="ask"):
        if e.get("type") == "tool_start" and e.get("awaiting_confirmation"):
            assert S.resolve_tool_decision(e["approval_id"], "allow", session_id="s"); at[0] = time.monotonic(); say(kind="approved", n=n)
        if e.get("type") == "tool_end": result = str(e.get("result"))[:160]
    say(kind="ran", n=n, executed=bool(ran), wait_s=round(ran[0] - at[0], 3) if ran and at[0] else None, result=result, forks=forks[0], encodes=encodes[0])
import subprocess
e0, end = encodes[0], time.monotonic() + 60; n = 0
while time.monotonic() < end: subprocess.run(["true"], preexec_fn=lambda: None); n += 1; time.sleep(0.02)
say(kind="soak", starts=n, encodes=encodes[0] - e0, forks=forks[0]); os._exit(0)
'''

def trial(backend, calls, limit):
    d = Path(tempfile.mkdtemp()); out = d / "log"; out.touch(); (d / "child.py").write_text(CHILD, encoding="utf-8")
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(d / "home"), "OPENBLAS_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1"}
    with open(d / "err", "w") as err:
        p = subprocess.Popen([sys.executable, str(d / "child.py"), str(out), str(backend), str(calls), str(limit)], env=env, stdout=err, stderr=err, start_new_session=True)
        try: rc = p.wait(limit)
        except subprocess.TimeoutExpired:
            rc = "stuck"
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.startswith("{") and l.endswith("}")]
    ran = [r for r in rows if r["kind"] == "ran"]
    st = d / "log.stacks"; beats = [r for r in rows if r["kind"] == "beat"]
    frozen = None
    if beats:
        last = beats[-1]; since = next(b["t"] for b in beats if b["encodes"] == last["encodes"]); frozen = round(last["t"] - since, 1)
    return dict(rc=rc, setup=next((r for r in rows if r["kind"] == "setup"), None), approved=sum(r["kind"] == "approved" for r in rows),
                executed=sum(r["executed"] for r in ran), max_wait_s=max((r["wait_s"] or 0 for r in ran), default=None), last=ran[-1] if ran else None, embedder_silent_s=frozen, slowest_encode_s=beats[-1]["slowest"] if beats else None, beats=len(beats), soak=next((r for r in rows if r["kind"] == "soak"), None),
                stacks=st.read_text()[-6000:] if rc == "stuck" and st.exists() else "", err=(d / "err").read_text(errors="replace")[-1500:] if rc != 0 else "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state"); ap.add_argument("--checkout"); ap.add_argument("--out")
    ap.add_argument("--trials", type=int, default=3); ap.add_argument("--calls", type=int, default=40); ap.add_argument("--limit", type=int, default=240)
    a, _ = ap.parse_known_args()
    try:
        from huggingface_hub import snapshot_download
        snapshot_download("unsloth/bge-small-en-v1.5")
    except Exception as e: print("prefetch:", e)
    b = Path(a.checkout).resolve() / "studio" / "backend"
    obs = dict(state=a.state, calls=a.calls, trials=[])
    for i in range(a.trials):
        t = trial(b, a.calls, a.limit); obs["trials"].append(t)
        Path(a.out).write_text(json.dumps(obs, indent=1), encoding="utf-8")
        print(a.state, i, t["rc"], "approved", t["approved"], "executed", t["executed"], "max wait", t["max_wait_s"], "silent", t["embedder_silent_s"], "slowest", t["slowest_encode_s"], "soak", t["soak"], t["last"], flush=True)
        if t["rc"] != 0: print(t["stacks"][-3500:], t["err"], flush=True)
if __name__ == "__main__": main()
