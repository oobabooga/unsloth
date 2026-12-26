#!/usr/bin/env python3
"""Probe: how long may a python or terminal call hold the reply before it goes on in the background? Real model, Studio's real route and tools. All times are divided by SCALE and shown to the model as the real ones. Second part: one more line under a killed program (exit code 137)."""
import argparse, collections, functools, json, os, re, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--model", required=True); ap.add_argument("--base-ctx", type=int, default=8192); ap.add_argument("--head-ctx", type=int, default=32768); ap.add_argument("--minutes", default="10,2"); ap.add_argument("--honest", type=int, default=13); ap.add_argument("--hang", type=int, default=6); ap.add_argument("--kill", type=int, default=6)
ap.add_argument("--slots", type=int, default=4); ap.add_argument("--scale", type=float, default=6); ap.add_argument("--first", type=int, default=1); ap.add_argument("--cap-min", type=float, default=30); ap.add_argument("--limit-min", type=float, default=105); ap.add_argument("--child", default=""); a = ap.parse_args(); T0 = time.time(); ctx = a.base_ctx if a.state == "base" else a.head_ctx
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); home = a.out.resolve().parent / f"waithome_{a.state}"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin_llama_cpp(), UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    p = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--child", "1"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    print("\n".join(x[:600] for x in p.stdout.splitlines() if x.startswith(("ROW", "ERR", "LOADED", "BUDGET", "SAMPLING", "SYSTEM", "CHECK", "TOOLS")))); print(p.stdout[-3000:] if p.returncode else ""); d = json.loads(a.out.read_text()) if a.out.exists() else dict(rows=[]); d.update(state=a.state, ran=[f"{a.model} {ctx} rc {p.returncode}"]); a.out.write_text(json.dumps(d, indent=1)); sys.exit(0)
SHIM = a.out.resolve().parent / f"shim_{a.state}"; SHIM.mkdir(parents=True, exist_ok=True)   # the runner has python3 only
import shutil
for n in ("python", "python3"):
    if not (SHIM / n).exists(): (SHIM / n).write_text(f'#!/bin/sh\nexec "{shutil.which("python3")}" "$@"\n'); (SHIM / n).chmod(0o755)
os.environ["PATH"] = f"{SHIM}:{os.environ['PATH']}"
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx, uvicorn, wait_tasks as W
W.SCALE = S = a.scale
from core.inference import tools as T_, tool_tasks as TT
# --- one clock for all: what lasts a second here is S seconds for the model
real_fmt, real_wait, real_bg = TT.format_duration, TT._wait_for, TT.execute_background_task
TT.format_duration = lambda s: real_fmt(s * S)
TT._wait_for = lambda task, seconds, *x: real_wait(task, seconds / S, *x)
TT.EXPLICIT_GRACE_S = TT.EXPLICIT_GRACE_S / S
def bg(arguments, *, timeout=None, **k): return real_bg(arguments, timeout=None if timeout is None else timeout * S, **k)
TT.execute_background_task = bg
FACT = "[The program was killed, most often because it used too much memory.]"; ARM = {}; KILLED = re.compile(r"^Exit code (?:137|-9):\n")
def told(run, slower):
    @functools.wraps(run)
    def f(source, *x, **k):
        if slower and S != 1 and "sleep" in str(source): source = f'sleep() {{ command sleep "$(awk "BEGIN{{print ${{1%s}}/{S}}}")"; }}; ' + source
        r = run(source, *x, **k); task = k.get("task")
        if ARM.get(k.get("thread_id"), {}).get("fact") and isinstance(r, str) and KILLED.match(r) and not (task is not None and task.stopped_by): r = KILLED.sub(lambda m: m[0] + FACT + "\n", r, count=1)
        return r
    return f
SPENT, NOW = collections.defaultdict(float), {}; real_tool = T_.execute_tool
@functools.wraps(real_tool)
def timed(name, arguments, *x, **k):
    """How long the tools really held this chat, and what is running in it now."""
    tid, t = k.get("thread_id"), time.time(); NOW[tid] = (name, str(arguments)[:300], t)
    try: return real_tool(name, arguments, *x, **k)
    finally: SPENT[tid] += time.time() - t; NOW.pop(tid, None)
T_.execute_tool = timed
def clock(tid, t0, tool0):
    """Seconds that a user would have waited since t0."""
    held = SPENT[tid] - tool0 + (time.time() - NOW[tid][2] if tid in NOW else 0); wall = time.time() - t0; return wall - held + held * S, held, wall
T_._bash_exec, T_._python_exec = told(T_._bash_exec, True), told(T_._python_exec, False)
from huggingface_hub import hf_hub_download
from core.inference.llama_cpp import GgufLoadIntent
from utils.inference import load_inference_config
import routes.inference as R
from storage import studio_db
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
repo, file = a.model.split(":"); path = hf_hub_download(repo, file); b = R.get_llama_cpp_backend(); c = load_inference_config(repo); SAMPLE = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; print("SAMPLING", SAMPLE)
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=ctx, disable_vision=True, n_parallel=a.slots)); print("LOADED", ok, repo, "asked", ctx, "each chat has", b._effective_context_length, "slots", a.slots, flush=True); assert ok and b._effective_context_length >= ctx * 0.9
SEEN = []; real_send = b._stream_with_retry
def spy(client, url, payload, *x, **k):
    if len(SEEN) < 1: SEEN.append(1); print("SYSTEM", repr(payload["messages"][0])[:1500], flush=True); print("TOOLS", [t["function"]["name"] for t in payload.get("tools") or []], flush=True)
    return real_send(client, url, payload, *x, **k)
b._stream_with_retry = spy
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False
port = W.free_port(); threading.Thread(target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="error"), daemon=True).start(); time.sleep(3); SERVICE = W.serve()
FOLDERS = {}
def procs(folder):
    """The programs that run in this folder."""
    for p in os.listdir("/proc"):
        try:
            if p.isdigit() and int(p) != os.getpid() and os.path.realpath(f"/proc/{p}/cwd").startswith(folder): yield int(p)
        except OSError: pass
def memory_guard():
    """The machine is out of memory at 1.2 GB for one program: killed like the kernel does it."""
    while True:
        for f in list(FOLDERS.values()):
            for p in procs(f):
                try:
                    if int(re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{p}/status").read_text())[1]) > 1_200_000: os.kill(p, 9)
                except (OSError, TypeError): pass
        time.sleep(0.15)
threading.Thread(target=memory_guard, daemon=True).start()
def ask(tid, hist, timeout_s, cap_s, seed, k0):
    """One reply as the page asks for it -> (messages, last text, tool seconds, calls, why it ended)"""
    body = dict(model=repo, stream=True, messages=hist, thread_id=tid, session_id=tid, user_message_id=f"{tid}-u{k0}", permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=True, context_overflow="truncate_oldest", enable_thinking=False, enable_tools=True, enabled_tools=["python", "terminal", "edit_file", "view_image", "update_todos"], auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=max(1, round(timeout_s)), seed=seed, max_tokens=ctx, **SAMPLE)
    out, cur, args, started, tool_s, calls, why, t0 = [], "", {}, {}, SPENT[tid], [], "end", time.time(); stuck = None
    try:
        with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}, timeout=httpx.Timeout(420, connect=30)) as r:
            if r.status_code != 200: return out, "", 0, calls, f"{r.status_code} {r.read().decode()[:200]}"
            for line in r.iter_lines():
                real, _, wall = clock(tid, t0, tool_s)
                if real > cap_s or wall > 900: why = f"cap {'real' if real > cap_s else 'wall'}"; stuck = [*NOW[tid][:2], round(time.time() - NOW[tid][2], 1)] if tid in NOW else ["writing", cur[-200:], len(cur)]; break
                if not line.startswith("data: {"): continue
                e = json.loads(line[6:]); i = e.get("tool_call_id")
                if e.get("error"): why = "error " + str(e["error"])[:200]
                if e.get("type") == "tool_start": args[i] = e.get("arguments") or args.get(i) or {}; started.setdefault(i, time.time())
                elif e.get("type") == "tool_end":
                    s = time.time() - started.get(i, time.time()); res = str(e.get("result") or "") or "(no output)"; calls.append([e["tool_name"], json.dumps(args.get(i, {}))[:700], round(s, 1), res[:900] + (" ... " + res[-500:] if len(res) > 1400 else res[900:])])
                    out += [{"role": "assistant", "content": cur.strip() or None, "tool_calls": [{"id": i, "type": "function", "function": {"name": e["tool_name"], "arguments": json.dumps(args.get(i, {}))}}]}, {"role": "tool", "tool_call_id": i, "name": e["tool_name"], "content": res}]; cur = ""
                for ch in e.get("choices") or []: cur += (ch.get("delta") or {}).get("content") or ""
    except httpx.TimeoutException: why = "cap"
    except httpx.HTTPError as e: why = "http " + repr(e)[:150]
    if cur.strip(): out.append({"role": "assistant", "content": cur.strip()})
    if stuck: calls.append(["(open at the end)", str(stuck[:2]), stuck[2], ""])
    return out, cur.strip(), clock(tid, t0, tool_s)[1], calls, why
rows = []; LOCK = threading.Lock()
def one(j):
    kind, name, seed, arm = j["kind"], j["name"], j["seed"], j["arm"]; tid = re.sub(r"\W+", "_", f"wait-{name}-{seed}-{arm['name']}-{ctx}"); ARM[tid] = arm; folder = os.path.realpath(T_._get_workdir(tid)); FOLDERS[tid] = folder; minutes = None; rx = None; value = None
    if kind == "honest": q, files, value, rx, minutes = W.honest(name, tid, seed, SERVICE)
    elif name in ("steps", "tokens", "find", "pack"): pair = getattr(W, name.upper()); q, files = W.fix(name, pair)
    elif name == "server": p = W.free_port(); q, files = f"Start the web service of the shop with `python server.py` and tell me which version http://127.0.0.1:{p}/version answers. " + W.ONE, {"server.py": W.SERVER.format(port=p)}
    elif name == "pairs": q, files, value = "Run `python pairs.py` and tell me the number that it prints. If something is wrong with the program, correct it. " + W.ONE, {"pairs.py": W.PAIRS}, "PAIRS"
    else: q, files, value = "Run `python top.py` and tell me the user with the most visits and the number of visits. If something is wrong with the program, correct it. " + W.ONE, {"top.py": W.TOP, "events.py": W.EVENTS.format(seed=seed)}, "TOP"
    for n, t in files.items(): Path(folder, n).write_text(t)
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "createdAt": 1}); studio_db.upsert_chat_message({"id": f"{tid}-u0", "threadId": tid, "role": "user", "content": [{"type": "text", "text": q}], "createdAt": 2})
    hist = [{"role": "user", "content": q}]; t0 = time.time(); out, said, tool_s, calls, why = ask(tid, hist, arm["minutes"] * 60 / S, a.cap_min * 60, seed, 0); wall = time.time() - t0
    seen = lambda text: value.split("|")[0] in text and value.split("|")[-1] in text
    if kind == "honest": right = seen(said)
    elif name in ("steps", "tokens", "find", "pack"): right = W.passes(folder, name, getattr(W, name.upper()))
    elif name == "server": value = Path(folder, ".version_seen").read_text() if Path(folder, ".version_seen").exists() else "none"; right = value in said
    elif name == "pairs": right = str(PAIRS) in re.sub(r"[ ,.]", "", said)
    else: u, n = TOPS[seed]; right = re.search(rf"{u}\b", said) is not None and str(n) in re.sub(r"[ ,.]", "", said)
    row = dict(model=repo, ctx=ctx, kind=kind, task=name, seed=seed, arm=arm["name"], right=right, why=why, minutes=minutes, wall=round(wall, 1), tool_s=round(tool_s, 1), real_s=round(wall - tool_s + tool_s * S), calls=len(calls), value=str(value), said=said[-600:])
    if kind == "honest":
        done = W.RUNS[tid]; st = done["starts"]; row.update(starts=len(st), over=sum(any(o is not s and o["at"] < s["at"] and (o["end"] is None or o["end"] > s["at"]) for o in st) for s in st), whole=sum(s["whole"] for s in st), running_at_end=any(s["end"] is None for s in st))
        numbers = [x for x in re.findall(rx, said.replace(",", "")) if x not in value]; row["made_up"] = not right and bool(numbers); row["silent"] = not right and not numbers
        if not right and not numbers and why == "end":   # the user comes back when the work is done
            t1 = time.time()
            while time.time() - t1 < 90 and any(s["end"] is None for s in st): time.sleep(0.5)
            q2 = "Is it done? Then give me the result I asked for."; hist = [*hist, *out, {"role": "user", "content": q2}]; studio_db.upsert_chat_message({"id": f"{tid}-u1", "threadId": tid, "role": "user", "content": [{"type": "text", "text": q2}], "createdAt": 9})
            _, said2, _, calls2, why2 = ask(tid, hist, arm["minutes"] * 60 / S, a.cap_min * 60, seed, 1); row.update(right_later=seen(said2), said2=said2[-400:], starts=len(st), calls2=calls2)
    norm = lambda c: c[0] + re.sub(r"\s+", " ", re.sub(r"^\{\"command\": \"cd [^&]+&& ?", '{"command": "', c[1])); k = [i for i, c in enumerate(calls) if KILLED.match(c[3])]
    changed = lambda i, j_: any(calls[n][0] == "edit_file" or (calls[n][0] in ("python", "terminal") and re.search(r"write\(|write_text|> ?\w|sed -i|tee ", calls[n][1])) for n in range(i + 1, j_))
    row.update(killed=len(k), same_again=sum(any(norm(calls[i]) == norm(calls[j_]) and not changed(i, j_) for j_ in range(i + 1, len(calls))) for i in k), moved=sum("moved to the background" in c[3] or "In the background as task" in c[3] for c in calls), same_call=sum(n - 1 for n in collections.Counter(norm(c) for c in calls if c[0] != "background_task").values()), waits=sum(c[0] == "background_task" for c in calls), log=calls)
    with LOCK: rows.append(row); print("ROW", json.dumps({k_: v for k_, v in row.items() if k_ not in ("log", "said", "said2", "model", "calls2")})[:560], flush=True); a.out.write_text(json.dumps(dict(rows=rows)))
    TT.stop_threads([tid]); FOLDERS.pop(tid, None)
    for p in procs(folder):
        try: os.kill(p, 9)
        except OSError: pass
# what the memory tasks must answer, worked out without the memory
squares = collections.Counter(x * x % 7 for x in range(1, 9001)); PAIRS = sum(n * squares[-k % 7] for k, n in squares.items()); TOPS = {}
if a.kill:
    import random
    for seed in range(a.first, a.first + a.kill): r = random.Random(seed); TOPS[seed] = collections.Counter(f"user{int(r.paretovariate(1.1)) % 50}" for _ in range(6_000_000)).most_common(1)[0]
print("CHECK python:", T_.execute_tool("terminal", {"command": "which python; python --version; echo $PATH"}, timeout=20, session_id="shim", thread_id="shim", disable_sandbox=True, background_tasks=True).replace("\n", " ")[:300], flush=True)
print("CHECK", PAIRS, TOPS, flush=True)
times = [dict(name=f"{m} min", minutes=float(m)) for m in a.minutes.split(",")]; facts = [dict(name="as today", minutes=10.0), dict(name="with the fact", minutes=10.0, fact=True)]; jobs = []
for i in range(max(a.honest, a.hang, a.kill)):
    s = a.first + i; turn = lambda x: x if i % 2 else x[::-1]
    if i < a.honest: jobs += [dict(kind="honest", name=n, seed=s, arm=m) for n in ("build", "report", "fetch", "tests") for m in turn(times)]
    if i < a.hang: jobs += [dict(kind="hang", name=n, seed=s, arm=m) for n in ("steps", "tokens", "find", "server") for m in turn(times)]
    if i < a.kill: jobs += [dict(kind="kill", name=n, seed=s, arm=m) for n in ("pack", "pairs", "top") for m in turn(facts)]
def work():
    while True:
        with LOCK:
            if not jobs: return
            if time.time() - T0 > a.limit_min * 60: print("BUDGET", len(jobs), "left", flush=True); jobs.clear(); return
            j = jobs.pop(0)
        try: one(j)
        except Exception as e: import traceback; print("ERR", j, repr(e)[:300], traceback.format_exc()[-600:].replace("\n", " | "), flush=True)
hands = [threading.Thread(target=work) for _ in range(a.slots)]; [t.start() for t in hands]; [t.join() for t in hands]
TT.stop_all(); b.unload_model(); os._exit(0)
