"""Answers and thoughts longer than the window, on the real Studio server, sent and continued as the app does. Every answer has one right form, scored line by line."""
import argparse, json, os, re, socket, sys, tempfile, threading, time, urllib.request, urllib.error, datetime
ap = argparse.ArgumentParser()
for k, d in dict(repo=None, file=None, ctx="4096", out=None, arm="base", lists="squares,days,times,words", modes="plain,tools", maths="", chat="temporary", seeds="1").items(): ap.add_argument("--" + k, default=d)
ap.add_argument("--limit", type=float, default=600); ap.add_argument("--budget-min", type=float, default=95); a = ap.parse_args(); T0 = time.time()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compact_model_eval import pin_llama_cpp
print("LLAMA_CPP", pin_llama_cpp(), flush=True)
os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="talkhome_")
sys.path.insert(0, os.environ["STUDIO_BACKEND"])
import uvicorn
from huggingface_hub import hf_hub_download
import main as studio_main
from auth import authentication as auth
from routes import inference as R
from core.inference.llama_cpp import GgufLoadIntent
import core.inference.llama_cpp as L
from storage import studio_db
print("TREE", L.__file__, flush=True)
app = studio_main.app
for f in (auth.get_current_subject, auth.get_current_subject_allow_password_change): app.dependency_overrides[f] = lambda: "unsloth"
path = hf_hub_download(a.repo, a.file); b = R.get_llama_cpp_backend(); N = [0]; real = b._stream_with_retry
def spy(client, url, payload, *x, **k): N[0] += 1; return real(client, url, payload, *x, **k)
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")); threading.Thread(target=server.run, daemon=True).start()
while not server.started: time.sleep(0.5)
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(); TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
def say(n):
    if n < 20: return ONES[n]
    if n < 100: return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    return ONES[n // 100] + " hundred" + (" " + say(n % 100) if n % 100 else "")
day = lambda n: datetime.date(2027, 1, 1) + datetime.timedelta(n)
LISTS = {
 "squares": ("Write a list of the numbers 1 to 400 with their squares, one per line, each line exactly like this: 12: 144. No other text, leave nothing out.", [f"{n}: {n * n}" for n in range(1, 401)]),
 "days": ("Write every day of the year 2027 with its weekday, one per line, each line exactly like this: 2027-01-01 Friday. No other text, leave nothing out.", [f"{day(n)} {day(n):%A}" for n in range(365)]),
 "times": ("Write the whole times table from 1 x 1 to 20 x 20 row by row, one product per line, each line exactly like this: 3 x 4 = 12. All 400 lines, no other text, leave nothing out.", [f"{i} x {k} = {i * k}" for i in range(1, 21) for k in range(1, 21)]),
 "words": ("Write the numbers 1 to 500 in English words, one per line, each line exactly like this: 121: one hundred twenty-one. No other text, leave nothing out.", [f"{n}: {say(n)}" for n in range(1, 501)])}
def post(body, on, t0):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x"})
    try:
        with urllib.request.urlopen(req, timeout=a.limit + 60) as r:
            for line in r:
                line = line.decode("utf-8", "replace").strip()
                if line.startswith("data: ") and line != "data: [DONE]": on(json.loads(line[6:]))
                if time.time() - t0 > a.limit: return
    except urllib.error.HTTPError as e: on({"http_error": e.code, "text": e.read().decode("utf-8", "replace")[:800]})
def ask(prompt, name, seed, think, tools, ctx):
    tid = f"talk-{ctx}-{a.arm}-{name}-{seed}-{int(tools)}"; t0 = time.time(); N[0] = 0; msgs = [{"role": "user", "content": prompt}]
    if a.chat == "saved":
        studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1})
        studio_db.upsert_chat_message({"id": tid + "-0", "threadId": tid, "role": "user", "content": [{"type": "text", "text": prompt}], "createdAt": 2})
    body = dict(model=a.repo, stream=True, stream_options={"include_usage": True}, context_overflow="truncate_oldest", temperature=0.6, top_p=0.95, top_k=20, min_p=0.01, seed=seed, session_id=tid, **({"thread_id": tid} if a.chat == "saved" else {}), enable_thinking=think,
                **(dict(permission_mode="off", sandbox_level="low", enable_tools=True, enabled_tools=["python"], auto_heal_tool_calls=True, max_tool_calls_per_message=20) if tools else dict(enable_tools=False)))
    thought = answer = why = ""; n = 0; error = None; used = 0
    while True:
        fin = {}; th, an = [""], [""]
        def on(e):
            nonlocal error, used
            for c in e.get("choices") or []:
                d = c.get("delta") or {}; th[0] += d.get("reasoning_content") or ""; an[0] += d.get("content") or ""
                if c.get("finish_reason"): fin["finish"] = c["finish_reason"]
            if "reasoning_checkpoint" in e: fin["checkpoint"] = e["reasoning_checkpoint"]
            if e.get("type") == "tool_start" or "tool_start" in e: used += 1
            if "http_error" in e or e.get("error"): error = str(e)[:500]
        post(dict(body, messages=msgs + ([{"role": "assistant", "content": answer, **({"reasoning_content": thought} if thought else {})}] if n else []), **({"continue_final_message": True} if n else {})), on, t0)
        thought += th[0]; answer += an[0]
        if time.time() - t0 > a.limit: why = "time limit of this test"; break
        if fin.get("finish") != "length" or fin.get("checkpoint") is False: why = f"finish {fin.get('finish')}"; break
        n += 1
        if fin.get("checkpoint") is None and (len(thought) + len(answer)) / 4 >= ctx * 3 // 4: why = "the app does not continue a reply this long"; break
        if n > 3: why = "the app stops continuing here"; break
    return dict(arm=a.arm, task=name, seed=seed, think=think, tools=tools, chat=a.chat, ctx=ctx, stopped=why, legs=n + 1, requests=N[0], tool_calls=used, secs=round(time.time() - t0, 1), thought_chars=len(thought), answer_chars=len(answer), error=error, answer_head=answer[:300], answer_tail=answer[-700:], thought_tail=thought[-500:]), answer
def boxed(text): m = re.findall(r"\\boxed\s*\{\s*([^{}]*)\}", text); m = m or re.findall(r"answer is\D{0,20}?(-?\d[\d,]*)", text, re.I); return re.sub(r"[^\d-]", "", m[-1]) if m else ""
out = {"arm": a.arm, "repo": a.repo, "runs": []}
def keep(row): out["runs"].append(row); json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False); print("RUN", json.dumps({k: row[k] for k in ("task", "seed", "tools", "right", "of", "twice", "stopped", "legs", "requests", "secs", "thought_chars", "answer_chars")}), flush=True)
for ctx in map(int, a.ctx.split(",")):
    ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=1)); b._stream_with_retry = spy
    print("LOADED", ok, a.repo, "asked", ctx, "effective", b._effective_context_length, "tools", b.supports_tools, "reasoning", b.supports_reasoning, "resumes", getattr(b, "_resumes_thoughts", None), flush=True)
    for seed in map(int, a.seeds.split(",")):
        for name in filter(None, a.lists.split(",")):
            for mode in a.modes.split(","):
                if time.time() - T0 > a.budget_min * 60: continue
                prompt, want = LISTS[name]; row, text = ask(prompt, name, seed, False, mode == "tools", ctx)
                got = [re.sub(r"[*`]", "", l).strip().rstrip(".") for l in text.split("\n")]; got = [l.lower() for l in got if l]; have = set(got); w = [x.lower() for x in want]
                row.update(right=sum(x in have for x in w), of=len(w), twice=sum(got.count(x) > 1 for x in set(w) & have), order=[x for x in got if x in set(w)] == [x for x in w if x in have]); keep(row)
        if a.maths:
            P = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "thought_problems.json"))); lo, hi, step = map(int, a.maths.split(":"))
            for p in P[lo:hi:step]:
                if time.time() - T0 > a.budget_min * 60: continue
                row, text = ask(p["q"] + "\n\nPut the final answer in \\boxed{}.", p["id"], seed, True, False, ctx); row.update(right=int(boxed(text) == re.sub(r"[^\d-]", "", str(p["a"]))), of=1, twice=0, given=boxed(text)); keep(row)
print("DONE", flush=True); b.unload_model(); os._exit(0)
