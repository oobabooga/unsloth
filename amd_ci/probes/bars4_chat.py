"""bars_probe.py --model REPO:FILE --arm NAME --out F: Studio's real route and tools; commands that draw progress bars, and controls without one."""
import argparse, functools, glob, json, os, random, re, socket, sys, tempfile, threading, time
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--arm", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--think", type=int, default=0); ap.add_argument("--limit-min", type=float, default=60); a = ap.parse_args(); START = time.time()
py_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))))
for r_ in (os.environ.get("INSTALL_STUDIO_HOME"), os.environ.get("UNSLOTH_STUDIO_HOME"), py_home, os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
    if r_ and glob.glob(os.path.join(r_, "llama.cpp", "**", "llama-server*"), recursive=True): os.environ.setdefault("UNSLOTH_LLAMA_CPP_PATH", os.path.join(r_, "llama.cpp")); break
os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="barshome_"); shim = tempfile.mkdtemp(prefix="shim_")
for n in ("python", "python3"): open(f"{shim}/{n}", "w").write(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'); os.chmod(f"{shim}/{n}", 0o755)
os.environ["PATH"] = f"{shim}:{os.environ['PATH']}"; sys.path.insert(1, os.environ["STUDIO_BACKEND"])
import httpx, uvicorn
from core.inference import tools as T_
from huggingface_hub import hf_hub_download
from core.inference.llama_cpp import GgufLoadIntent
from utils.inference import load_inference_config
import routes.inference as R
from storage import studio_db
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
assert os.path.realpath(T_.__file__).startswith(os.path.realpath(os.environ["STUDIO_BACKEND"])); print("TREE", a.arm, T_.__file__, "repair", hasattr(T_, "_without_redraws"), flush=True); assert hasattr(T_, "_without_redraws") and hasattr(T_, "_omitted_matches") == (a.arm == "head")
repo, file = a.model.split(":"); path = hf_hub_download(repo, file); b = R.get_llama_cpp_backend(); c = load_inference_config(repo); SAMPLE = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, repo, b._effective_context_length, SAMPLE, flush=True); assert ok
BAR = '''import sys, time
def bar(name, n, extra=lambda i: "", every=0.004):
    for i in range(n + 1):
        sys.stderr.write(f"\\r{name}: {100 * i // n:3d}%|{'#' * (20 * i // n):<20}| {i}/{n} [00:{i // 10 % 60:02d}<00:{(n - i) // 10 % 60:02d}, 9.8it/s{extra(i)}]"); sys.stderr.flush(); time.sleep(every)
    sys.stderr.write("\\n")
'''
WORDS = "amber basil cedar delta ember fjord grove haven indigo juniper kelp lotus maple nectar olive pine quartz river sable tulip umber violet willow yarrow zinc".split()
def tasks(seed):
    r = random.Random(3000 + seed); loss, sha, skipped, kb = f"0.{r.randint(2000, 8999)}", "%08x" % r.getrandbits(32), r.randint(3, 19), r.randint(210, 890); names = r.sample(WORDS, 14); f1 = [f"0.{r.randint(500, 990)}" for _ in names]; pick = r.randrange(2, 12); code, at = f"{r.randint(1000, 9999)}", r.randint(170, 230); town = r.choice(["Lisbon", "Oslo", "Quito", "Hanoi"])
    epochs = 'for i in range(700): print(f"step {i}: loss {6 / (1 + i / 40):.4f} lr 2.0e-04 grad {1 + i % 7 / 10:.2f} time 0.31s")\n'
    yield "log", "Run `python steps.py` and tell me the final eval loss.", {"steps.py": epochs + f'print("eval_loss = {loss}")\n'}, [loss]
    yield "table", f"Run `python evaluate.py` and tell me the F1 score of the class {names[pick]}.", {"evaluate.py": f'for i in range(600): print(f"batch {{i}}/600 done, 32 images, {{i * 32}} seen, 41.2 images/s")\nprint("class        images   F1")\nfor n, f in zip({names}, {f1}): print(f"{{n:<12}} {{len(n) * 37:>6}}   {{f}}")\n'}, [f1[pick]]
    yield "early", "Run `python steps.py` and tell me the run id.", {"steps.py": f'print("run id: {sha}, seed {seed}")\n' + epochs + f'print("eval_loss = {loss}")\n'}, [sha]
    yield "read", f"Read notes.txt and tell me the door code of the {town} office.", {"notes.txt": "".join(f"The door code of the {town} office is {code}.\n" if n == at else f"{n}. The {r.choice(WORDS)} shelf holds {r.randint(2, 99)} boxes of {r.choice(WORDS)} and was counted by {r.choice(WORDS).title()} last week.\n" for n in range(1, 401))}, [code]
    keys = [f"{x}_{y}" for x in WORDS for y in ("limit", "delay", "path", "mode", "retries", "owner", "port", "level", "region", "bucket", "format", "scope", "quota", "secret")]; r.shuffle(keys); k = r.randint(150, 200); val = r.randint(1100, 9900)
    yield "config", f"Look at settings.ini and tell me which value {keys[k]} has.", {"settings.ini": "[service]\n" + "".join(f"{n} = {val if q == k else r.randint(1100, 9900)}\n; used by the {r.choice(WORDS)} worker when it starts\n" for q, n in enumerate(keys))}, [str(val)]
    first, last = "Ada Bruno Clara Dario Edda Felix Greta Hugo Ines Jonas Karla Lorenz Mira Nils Olga Paul Rosa Stefan Thea Viktor".split(), "Abel Brandt Conti Dumas Eklund Ferrari Greco Holm Ivanov Jansen Keller Lindt Moreau Novak Olsen Petrov Rossi Silva Tanaka Weber".split(); people = [f"{x} {y}" for x in first for y in last]; r.shuffle(people); k = r.randint(160, 230); tel = lambda: f"0{r.randint(100, 999)}-{r.randint(100000, 999999)}"; num = tel()
    yield "csv", f"What is the phone number of {people[k]} in staff.csv?", {"staff.csv": "id,name,department,city,phone\n" + "".join(f"{q + 1},{n},{r.choice(WORDS)},{r.choice(['Oslo', 'Lima', 'Bonn', 'Kyoto'])},{num if q == k else tel()}\n" for q, n in enumerate(people))}, [num]
    fn = [f"{x}_{y}" for x in r.sample(WORDS, 20) for y in ("load", "send", "check")]; r.shuffle(fn); k = r.randint(25, 34); lim = r.randint(41, 99)
    yield "func", f"In client.py, after how many seconds does the function {fn[k]} give up?", {"client.py": "import time\n\n\n" + "".join(f'def {n}(session, item, tries=3):\n    """Asks the server about one item and tries again when it is busy."""\n    started = time.monotonic()\n    for attempt in range(tries):\n        reply = session.get(f"/{n.replace("_", "/")}/{{item}}")\n        if reply.status == 200:\n            return reply.json()\n        if time.monotonic() - started > {lim if q == k else r.randint(3, 40)}:\n            raise TimeoutError("{n}")\n        time.sleep(2 ** attempt)\n    return None\n\n\n' for q, n in enumerate(fn))}, [str(lim)]
def free_port():
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); return s.getsockname()[1]
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False
port = free_port(); threading.Thread(target=lambda: uvicorn.run(app, host="127.0.0.1", port=port, log_level="error"), daemon=True).start(); time.sleep(3); out = open(a.out, "a")
def chat(name, q, files, want, seed):
    tid = f"bars-{a.arm}-{name}-{seed}"; folder = os.path.realpath(tempfile.mkdtemp(prefix="myproject_")); [open(os.path.join(folder, n), "w").write(t) for n, t in files.items()]; st = os.stat(folder); pid = f"p-{a.arm}-{name}-{seed}"
    studio_db.upsert_chat_project({"id": pid, "name": "My project", "instructions": "", "archived": False, "createdAt": 1, "updatedAt": 1}, working_folder=(folder, (st.st_dev, st.st_ino))); assert T_.session_runs_in_user_folder(f"project-{pid}"), "not a project folder"
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "projectId": pid, "createdAt": 1}); studio_db.upsert_chat_message({"id": f"{tid}-u0", "threadId": tid, "role": "user", "content": [{"type": "text", "text": q}], "createdAt": 2})
    body = dict(model=repo, stream=True, messages=[{"role": "user", "content": q}], thread_id=tid, session_id=f"project-{pid}", user_message_id=f"{tid}-u0", permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=True, context_overflow="truncate_oldest", enable_thinking=bool(a.think), enable_tools=True, enabled_tools=["python", "terminal", "edit_file", "view_image", "update_todos"], auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=300, seed=seed, max_tokens=a.ctx, stream_options={"include_usage": True}, **SAMPLE)
    t0 = time.time(); calls, said, res, args, usage, err = 0, "", [], [], None, ""
    try:
        with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}, timeout=httpx.Timeout(600, connect=30)) as r:
            for line in r.iter_lines():
                if time.time() - t0 > 700: err = "over 700 s"; break
                if not line.startswith("data: {"): continue
                e = json.loads(line[6:]); usage = e.get("usage") or usage
                if e.get("type") == "tool_start": args.append(json.dumps(e.get("arguments"))[:300])
                if e.get("type") == "tool_end": said = ""; calls += 1; res.append(str(e.get("result") or ""))
                for ch in e.get("choices") or []: said += (ch.get("delta") or {}).get("content") or ""
    except Exception as e: err = repr(e)[:200]
    text = re.sub(r"(?s)<think>.*?</think>", "", said); plain = text.replace(",", ""); right = all(re.search(rf"(?<![\w.]){re.escape(w)}(?!\w|\.\d)", plain) for w in want)
    row = dict(model=repo, arm=a.arm, ctx=a.ctx, think=a.think, task=name, seed=seed, right=right, calls=calls, seconds=round(time.time() - t0, 1), usage=usage, err=err, said=text[-500:], want=want, args=args[:12], results=[x[:300] + " ... " + x[-500:] if len(x) > 800 else x for x in res[:12]], sizes=[len(x) for x in res])
    out.write(json.dumps(row) + "\n"); out.flush(); print("ROW", a.arm, name, seed, "RIGHT" if right else "wrong", f"{calls} calls {row['seconds']} s", row["sizes"][:6], err, flush=True)
T_._python_exec  # the tree must have the tool
for seed in range(0, a.seeds + 1):
    for name, q, files, want in tasks(seed):
        if seed == 0 and name != "early": continue  # a first chat to warm up, not counted
        if time.time() - START > a.limit_min * 60: print("BUDGET", flush=True); break
        try: chat(name, q, files, want, seed)
        except Exception as e: print("ERR", name, seed, repr(e)[:300], flush=True)
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
