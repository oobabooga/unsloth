"""How long a tool call waits for the cleaning of its own chat and of another one; does an output written meanwhile stay for good?"""
import json, os, statistics as S, sys, tempfile, threading, time
from pathlib import Path


def measure(files, size=1_000_000, cap=None):
    from core.inference import tools
    from routes import chat_history as ch
    keep = tools._SPILL_MAX_TOTAL_BYTES
    if cap: tools._SPILL_MAX_TOTAL_BYTES = cap
    body = lambda i: (f"{i:07d} " * (size // 8 + 1))[:size]
    out = {}

    def fill(chat, n):
        w = tools.get_sandbox_workdir(chat)
        for i in range(n): tools._spill_full_output(body(i), w, "")
        return Path(w, tools._SPILL_DIR)

    def during(chat, n, act):
        """act runs in another thread while the outputs of `chat` are cleaned; returns what act returned and the cleaning time."""
        d = fill(chat, n); have = len(list(d.glob("*.txt"))); real = tools._unlink_verified_spill; first = threading.Event(); got = []

        def unlink(*a):
            first.set(); return real(*a)
        tools._unlink_verified_spill = unlink
        t = threading.Thread(target=lambda: (first.wait(60), got.append(act()))); t.start()
        t0 = time.perf_counter()
        try: kept = ch.end_temporary_chats(ch.TemporaryChatsEnded(ids=[chat]), current_subject="unsloth")["kept"]
        finally: tools._unlink_verified_spill = real
        clean = time.perf_counter() - t0; t.join(120)
        return got[0] if got else None, clean, have, kept

    def enter(chat):
        t0 = time.perf_counter()
        with tools._session_in_flight(chat): return time.perf_counter() - t0

    def call(chat, code="print('hi')"):
        t0 = time.perf_counter(); r = tools.execute_tool("python", {"code": code}, session_id=chat, thread_id=chat); return time.perf_counter() - t0, r
    call("warmup1"); call("warmup1")
    own, other, clean = [], [], []
    for k in range(3):
        w, c, have, kept = during(f"own{files}x{k}", files, lambda: enter(f"own{files}x{k}")); own.append(w); clean.append(c)
        w, c, _, _ = during(f"cl{files}x{k}", files, lambda: enter("somebody-else")); other.append(w); clean.append(c)
    out["files at the start"] = have; out["kept"] = kept
    ms = lambda v: [round(x * 1000, 1) for x in v]
    out["cleaning ms"] = ms(clean); out["same chat waits ms"] = ms(own); out["another chat waits ms"] = ms(other)
    quiet = [call("somebody-else")[0] for _ in range(5)]
    busy = [during(f"b{files}x{k}", files, lambda: call("somebody-else")[0])[0] for k in range(5)]
    out["whole python call of another chat, quiet ms"] = ms(quiet); out["same during a cleaning ms"] = ms(busy)
    left = []
    for k in range(5):
        c = f"late{files}x{k}"; (t, r), _, _, kept = during(c, files, lambda: call(c, "for i in range(30001): print(i, i*i)"))
        again = ch.end_temporary_chats(ch.TemporaryChatsEnded(ids=[c]), current_subject="unsloth")["kept"]
        left.append(len(list(Path(tools.sandbox_root()).glob(f"{c}*/{tools._SPILL_DIR}/*.txt"))))
    out["output of a tool that began during the cleaning: files left after the next cleaning"] = left
    out["that tool's result, start"] = str(r)[:80]; out["it named a saved file"] = tools._SPILL_DIR in str(r)
    tools._SPILL_MAX_TOTAL_BYTES = keep
    return out


def both():
    return {"200 files of 1 MB (limit lifted)": measure(200, cap=10**9), "as Studio allows (64 MB)": measure(100)}


if __name__ == "__main__":
    os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))
    sys.path.insert(0, sys.argv[1] + "/studio/backend"); os.chdir(sys.argv[1] + "/studio/backend")
    print("MEASURED " + json.dumps(both(), indent=1), flush=True); os._exit(0)
