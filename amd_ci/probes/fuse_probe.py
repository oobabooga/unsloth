#!/usr/bin/env python3
"""Probe: Studio (as its page asks) and Mimir (PR head and with fixes) on the same tasks, the same loaded model and the same llama-server, one after the other, changing order. base and head run different seeds of the same plan. Observes only."""
import argparse, copy, gzip, http.client, json, os, random, re, shutil, signal, socket, subprocess, sys, tempfile, threading, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--state", required=True); A("--checkout", required=True, type=Path); A("--out", required=True, type=Path); A("--models", required=True, help="repo:file:think joined by ,"); A("--plan", required=True, help="ctx/ctx:task/task:seeds of base+seeds of head joined by ~"); A("--arms", default="studio,mimir_base,mimir_fix"); A("--limit", type=float, default=600); A("--job-min", type=float, default=230); A("--child", default="")
a = ap.parse_args(); T0 = time.time()
if not a.child:
    import own_stop
    from compact_model_eval import pin_llama_cpp
    end = own_stop.stop_at(a.state, a.job_min); os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); pin = pin_llama_cpp(); out = a.out.resolve(); rows_file = out.with_suffix(".rows.jsonl"); setup, rc = [], 0; work = Path(os.environ.get("AMD_CI_WORK", str(out.parent))) / f"fuse_{a.state}"; work.mkdir(parents=True, exist_ok=True)
    for n in ("base", "fix"): (work / f"mimir_{n}").write_bytes(gzip.decompress((HERE / f"mimir_{n}.gz").read_bytes())); (work / f"mimir_{n}").chmod(0o755)
    parts = [(m, c, tasks, seeds.split("+")[a.state == "head"]) for m in a.models.split(",") for part in a.plan.split("~") for ctxs, tasks, seeds in [part.split(":")] for c in ctxs.split("/")]
    for i, (m, ctx, tasks, seeds) in enumerate(parts):
        if not seeds: continue
        if time.time() > end - 120: setup.append(f"BUDGET not started: {m} {ctx} {tasks} {seeds}"); continue
        home = work / f"run{i}"; home.mkdir(exist_ok=True); env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), EVAL_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", BINS=str(work)); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        p = own_stop.run([sys.executable, __file__, "--child", f"{ctx}|{tasks}|{seeds}", "--state", a.state, "--checkout", str(a.checkout), "--out", str(rows_file), "--models", m, "--plan", "-", "--arms", a.arms, "--limit", str(a.limit), "--job-min", str(end)], end, env)
        (out.parent / f"child_{a.state}_{i}.log.txt").write_text(p.stdout[-400000:], errors="replace"); rc = rc or p.returncode; keys = ("TREE", "LOADED", "FLAGS", "BUDGET", "FATAL", "ERR", "ROW")
        setup += [f"{m} {ctx} {x[:500]}" for x in p.stdout.splitlines() if x.startswith(keys[:-1])] + ([] if p.returncode == 0 else [f"FATAL rc {p.returncode} {p.stdout[-900:]}"]); print("\n".join(x[:800] for x in p.stdout.splitlines() if x.startswith(keys)) + ("" if p.returncode == 0 else "\n" + p.stdout[-3000:]), flush=True)
    rows = [json.loads(x) for x in rows_file.read_text(encoding="utf-8").splitlines()] if rows_file.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, rc=rc, setup=setup, rows=rows), ensure_ascii=False), encoding="utf-8"); sys.exit(0)
CTX, TASKS, SEEDS = a.child.split("|"); CTX = int(CTX); STOP_AT = a.job_min
import rec, long_chat, mtasks
from mimir_tasks import make
from mimir_tui import Tui
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
repo, file, think = a.models.split(":"); repo = "unsloth/" + repo; THINKING = think == "1"; B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
from huggingface_hub import hf_hub_download
path = hf_hub_download(repo, file)
for i in range(2, int((re.search(r"-00001-of-(\d{5})", file) or [0, 1])[1]) + 1): hf_hub_download(repo, file.replace("-00001-of-", f"-{i:05d}-of-"))
file = re.sub(r"-00001-of-\d{5}", "", os.path.basename(file))
from core.inference import tools as T_, llama_cpp as L_
import routes.inference as R
import state.tool_approvals as TA_
from storage import studio_db
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
from compact_model_eval import page_sampling
b = R.get_llama_cpp_backend(); print("TREE", L_.__file__, flush=True)
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False
try: from run import _PARALLEL_DEFAULT_PLAIN as SLOTS
except Exception as e: SLOTS = 4; print("FLAGS slots default", repr(e)[:200], flush=True)
app.state.llama_parallel_slots = SLOTS; C = TestClient(app); variant = file.removeprefix(repo.split("/")[1].removesuffix("-GGUF") + "-").removesuffix(".gguf")
r = C.post("/v1/load", json={"model_path": repo, "gguf_variant": variant, "max_seq_length": CTX}); assert r.status_code == 200, r.text[:2000]
proc = b._process_env[0]; ARGV = list(map(str, proc.args)); PORT = int(ARGV[ARGV.index("--port") + 1]); KEY = open(ARGV[ARGV.index("--api-key-file") + 1]).read().split()[0] if "--api-key-file" in ARGV else ARGV[ARGV.index("--api-key") + 1] if "--api-key" in ARGV else ""
SAMPLE = page_sampling(repo, THINKING); REASON = {} if not getattr(b, "supports_reasoning", True) else {"thinking": {"type": "enabled" if THINKING else "disabled"}}
if THINKING:
    style, effort = b.reasoning_style, getattr(b, "_reasoning_effort_default", None) or "medium"; REASON = {"reasoning_effort": effort} if style == "reasoning_effort" else {"enable_thinking": True, "reasoning_effort": effort} if style == "enable_thinking_effort" else {"thinking": {"type": "enabled"}}
    if b.supports_preserve_thinking: REASON["preserve_thinking"] = bool(b.preserve_thinking_default)
from core.inference.tool_budget import DEFAULT_MAX_TOOL_CALLS_PER_MESSAGE as CAP
EFFECTIVE = b._effective_context_length; print("LOADED", repo, EFFECTIVE, "slots", SLOTS, "THINK", REASON, "SAMPLING", SAMPLE, "MAX CALLS", CAP, "ARGV", json.dumps(ARGV), flush=True); assert EFFECTIVE == CTX, EFFECTIVE
if T_._loaded_token_counter(EFFECTIVE) is None: print("FATAL: results would be cut by a guess, not measured", flush=True); os._exit(3)
BOX = [rec.Rec()]; SEED = [0]; LATE = threading.Event(); BUSY = [0, 0.0]; SHARED = {}; KWARGS = {"enable_thinking": THINKING}; ALLOWED = [0]
real, real_iter = b._stream_with_retry, b._iter_text_cancellable
def spy(client, url, payload, *x, **k):
    if "seed" in payload: print("FLAGS SEED sent by the app", flush=True)
    payload = {**payload, "seed": SEED[0] * 1000 + len(BOX[0].reqs)}; BOX[0].begin(payload); return real(client, url, payload, *x, **k)
def iter_spy(*x, **k):
    K = BOX[0]; row = K.reqs[-1] if K.reqs else None; buf = ""; stop = k.get("cancel_event") or (x[1] if len(x) > 1 else None)
    if stop is not None: threading.Thread(target=lambda: [LATE.wait(a.limit * 6) and stop.set()], daemon=True).start()
    for chunk in real_iter(*x, **k):
        if row is not None:
            buf += chunk if isinstance(chunk, str) else chunk.decode("utf-8", "replace"); *ls, buf = buf.split("\n")
            for l in ls: K.feed(row, l.strip())
        yield chunk
    if row is not None: K.feed(row, buf.strip())
b._stream_with_retry = spy; b._iter_text_cancellable = iter_spy
def allow():
    """The page runs with Run automatically; where it still asks, the user clicks Allow at once. Mimir asks nothing."""
    while True:
        time.sleep(0.1)
        for i, slot in list(TA_._pending.items()):
            if not slot["event"].is_set() and TA_.resolve_tool_decision(i, "allow"): ALLOWED[0] += 1
threading.Thread(target=allow, daemon=True).start()
text_of = lambda m: m["content"] if isinstance(m.get("content"), str) else "".join(p.get("text", "") for p in m.get("content") or [] if isinstance(p, dict))


class H(BaseHTTPRequestHandler):
    """Mimir's requests to the same server: the page's sampling where Mimir sends none, the thinking switch in the form llama-server reads."""
    protocol_version = "HTTP/1.1"
    def log_message(s, *x): pass
    def go(s, data=None):
        K = BOX[0]; row = None; body = data
        if data and "chat/completions" in s.path:
            q = json.loads(data); asked = {k: v for k, v in q.items() if k not in ("messages", "tools")}
            on = q.pop("enable_thinking", None)  # the page's template settings (effort, earlier thoughts) wherever Mimir wants the same switch
            if on is not None: q["chat_template_kwargs"] = dict(KWARGS) if on == THINKING else {"enable_thinking": on}
            if q.get("tools"):
                q["tools"] = [t for t in q["tools"] if t["function"]["name"] != "ask_user"]  # not offered without a user, as in `mimir run`
                for k, v in SHARED.items(): q.setdefault(k, v)
            q["seed"] = SEED[0] * 1000 + len(K.reqs); q["stream_options"] = {"include_usage": True}; q.get("stream") or q.pop("stream_options"); row = K.begin(q); row["asked"] = asked; body = json.dumps(q).encode()
        BUSY[0] += 1; c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1800)
        try:
            c.request(s.command, s.path, body, {"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})}); u = c.getresponse()
            s.send_response(u.status); s.send_header("Content-Type", u.getheader("Content-Type", "application/json")); s.send_header("Connection", "close"); s.end_headers()
            if row is not None: row["http"] = u.status
            if row is not None and "event-stream" in u.getheader("Content-Type", ""):
                for line in u: s.wfile.write(line); s.wfile.flush(); K.feed(row, line.decode("utf-8", "replace").strip())
            else:
                d = u.read(); s.wfile.write(d)
                if row is not None: K.whole(row, d.decode("utf-8", "replace"))
        except OSError as e:
            if row is not None: row["error"] = row["error"] or "client gone " + repr(e)[:200]
        finally: s.close_connection = True; c.close(); BUSY[0] -= 1; BUSY[1] = time.time()
    def do_GET(s): s.go()
    def do_POST(s): s.go(s.rfile.read(int(s.headers.get("Content-Length") or 0)))
px = ThreadingHTTPServer(("127.0.0.1", 0), H); px.daemon_threads = True; threading.Thread(target=px.serve_forever, daemon=True).start()


class Studio:
    """The chat as the page keeps it: every request sends the whole of it."""
    def __init__(s, arm, tid):
        s.tid, s.hist, s.n, s.events = tid, [], 0, []; studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "createdAt": 1}); s.dir = Path(T_._get_workdir(tid)); s.dir.mkdir(parents=True, exist_ok=True)
    def row(s, role, parts, meta=None):
        s.n += 1; studio_db.upsert_chat_message({"id": f"{s.tid}-{s.n}", "threadId": s.tid, "role": role, "content": parts, "createdAt": s.n + 1, "parentId": f"{s.tid}-{s.n - 1}" if s.n > 1 else None, **({"metadata": meta} if meta else {})})
    def ask(s, text, limit):
        s.hist.append({"role": "user", "content": text}); s.row("user", [{"type": "text", "text": text}]); LATE.clear(); timer = threading.Timer(limit, LATE.set); timer.start(); t0 = time.time(); why = ""; done, tr = [], {}
        for leg in range(4):
            body = dict(model=repo, stream=True, stream_options={"include_usage": True}, messages=copy.deepcopy(s.hist + done), thread_id=s.tid, session_id=s.tid, user_message_id=f"{s.tid}-{s.n}", cancel_id=f"cancel-{s.tid}-{s.n}-{leg}", permission_mode="off", bypass_permissions=False, sandbox_level="high", background_tool_calls=True, auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, tool_call_timeout=600, max_tool_calls_per_message=CAP, max_tokens=EFFECTIVE, mcp_enabled=False, mcp_server_ids=[], context_overflow="truncate_oldest", enable_tools=True, enabled_tools=["python", "terminal", "edit_file", "view_image", "update_todos"], **REASON, **SAMPLE)
            if leg: body["continue_final_message"] = True
            out, fin, check, err = s.stream(body, tr); done = done[:-1] + s.join(done[-1], out) if leg and done and done[-1]["role"] == "assistant" and not done[-1].get("tool_calls") else done + out
            if LATE.is_set() or fin != "length" or check is False or not done or done[-1]["role"] != "assistant" or done[-1].get("tool_calls"): break
            s.events.append(["continued by the page", leg + 1])
        timer.cancel(); why = "limit" if LATE.is_set() else "error" if err else "no answer" if not (done and done[-1]["role"] == "assistant" and (done[-1].get("content") or "").strip()) else ""; s.hist += done; parts = []
        for m in done:
            if m.get("reasoning_content"): parts.append({"type": "reasoning", "text": m["reasoning_content"]})
            if m["role"] == "assistant" and m.get("content"): parts.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []: parts.append({"type": "tool-call", "toolCallId": c["id"], "toolName": c["function"]["name"], "args": json.loads(c["function"]["arguments"]), "argsText": c["function"]["arguments"], "result": next((x["content"] for x in done if x.get("tool_call_id") == c["id"]), "")})
        s.row("assistant", parts, {"contextTruncation": tr} if tr else {"status": "ok"}); return why, err, time.time() - t0
    @staticmethod
    def join(old, new): return [{**new[0], "content": (old.get("content") or "") + (new[0].get("content") or "")}] + new[1:] if new and new[0]["role"] == "assistant" else [old] + new
    def stream(s, body, tr):
        out, cur, thought, calls, args, err, rnd, fin, check, start = [], "", "", {}, {}, "", None, None, None, 0
        def flush():
            nonlocal cur, thought
            for m in re.findall(r"<think>(.*?)(?:</think>|$)", cur, re.S): thought += m
            c, t = re.sub(r"<think>.*?(?:</think>|$)", "", cur, flags=re.S).strip(), thought.strip(); cur = thought = ""; return c, ({"reasoning_content": t} if t else {})
        with C.stream("POST", "/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1", "x-unsloth-timezone": "UTC", "x-unsloth-timezone-offset-minutes": "0", "x-unsloth-chat-model": "1"}) as r:
            if r.status_code != 200: err = f"HTTP {r.status_code} " + r.read().decode()[:300]
            else:
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]": continue
                    e = json.loads(line[6:])
                    if e.get("error"): err = str(e["error"])[:300]
                    if "reasoning_checkpoint" in e: check = e["reasoning_checkpoint"]
                    if isinstance(e.get("context_truncated"), dict): tr.update(e["context_truncated"]); s.events.append(["context_truncated", len(BOX[0].reqs), {k: v for k, v in e["context_truncated"].items() if isinstance(v, (int, bool, float))}])
                    if e.get("type") == "tool_start": args[e["tool_call_id"]] = e.get("arguments") or args.get(e["tool_call_id"]) or {}
                    elif e.get("type") == "tool_end":
                        i = e["tool_call_id"]; calls[i] = m = {"role": "tool", "tool_call_id": i, "name": e["tool_name"], "content": str(e.get("result") or "") or "(no output)"}; c, t = flush(); call = {"id": i, "type": "function", "function": {"name": e["tool_name"], "arguments": json.dumps(args.get(i, {}))}}; k = (e.get("provenance") or {}).get("round_id")
                        if out and k is not None and k == rnd and not c and not t: out[start]["tool_calls"].append(call); out.append(m)
                        else: start = len(out); out += [{"role": "assistant", "content": c or None, **t, "tool_calls": [call]}, m]
                        rnd = k
                    elif e.get("type") == "tool_model_note" and e["tool_call_id"] in calls: calls[e["tool_call_id"]]["extra_content"] = {"tool_model_suffix": e["suffix"]}
                    for c in e.get("choices") or []: d = c.get("delta") or {}; cur += d.get("content") or ""; thought += d.get("reasoning_content") or ""; fin = c.get("finish_reason") or fin
        said, t = flush()
        if said or t: out.append({"role": "assistant", "content": said or t["reasoning_content"], **t})
        return out, fin, check, err
    def compactions(s): return sum(e[0] == "context_truncated" for e in s.events)
    def close(s):
        for p in os.listdir("/proc"):
            try:
                if p.isdigit() and int(p) != os.getpid() and os.path.realpath(f"/proc/{p}/cwd").startswith(str(s.dir.resolve())): os.kill(int(p), 9)
            except OSError: pass


class Mimir:
    def __init__(s, arm, tid):
        s.bin = f"{os.environ['BINS']}/{arm}"; s.root = Path(tempfile.mkdtemp(prefix="mimir_")); s.dir, s.ag = s.root / "project", s.root / "agent"; s.dir.mkdir(); s.ag.mkdir(); s.events, s.tui = [], None
        model = {"name": "m", "input": ["text"], "limit": {"context": CTX}, **({"reasoning": True, "reasoningOptions": [{"type": "toggle"}]} if REASON else {})}
        if arm == "mimir_base" and CTX <= 8192: del model["limit"]  # told the 8K window it refuses every request
        (s.ag / "settings.json").write_text(json.dumps({"defaultProvider": "local", "defaultModel": "m", **({"model": {"thinkingEffort": "high" if THINKING else "off"}} if REASON else {})})); (s.ag / "models.json").write_text(json.dumps({"providers": {"local": {"name": "Local", "baseUrl": f"http://127.0.0.1:{px.server_port}/v1", "api": "openai-chat-completions", "auth": "none", "models": {"m": model}}}}))
        s.env = {"HOME": str(s.root), "PATH": os.environ["PATH"], "MIMIR_CODING_AGENT_DIR": str(s.ag), "MIMIR_MODELS_PATH": str(s.ag / "none.json"), "MIMIR_DISABLE_MODELS_FETCH": "1", "NO_PROXY": "127.0.0.1,localhost", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
    def journal(s):
        out = []
        for f in (s.ag / "sessions").glob("*/*.jsonl"):
            for l in f.read_text(errors="replace").splitlines():
                try: out.append(json.loads(l))
                except ValueError: pass
        return out
    def once(s, text, limit):
        t0 = time.time(); p = subprocess.Popen([s.bin, "run", "--no-approve", "--output", "jsonl", text], cwd=s.dir, env=s.env, stdin=subprocess.DEVNULL, stdout=open(s.root / "out", "w"), stderr=open(s.root / "err", "w"), start_new_session=True); why = err = ""
        try: p.wait(limit)
        except subprocess.TimeoutExpired: why = "limit"
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(p.pid, sig)
            except OSError: break
            time.sleep(1)
        secs = time.time() - t0 - 1; p.wait()
        if p.returncode and not why: why = "error"; err = (s.root / "err").read_text(errors="replace")[-600:]
        return why, err, secs
    def ask(s, text, limit):
        if s.tui is None:
            def idle():
                runs = [x["payload"]["status"] for x in s.journal() if x.get("type") == "run_lifecycle"]; return 0 if BUSY[0] or runs.count("started") * 2 > len(runs) else time.time() - BUSY[1]
            s.tui = Tui(s.bin, s.dir, s.env, idle); time.sleep(3)
        n = len(BOX[0].reqs); t0 = time.time(); why = s.tui.ask(text, lambda: len(BOX[0].reqs), limit, lambda: 1.5); secs = (BUSY[1] if BUSY[1] > t0 else time.time()) - t0; runs = [x["payload"] for x in s.journal() if x.get("type") == "run_lifecycle" and x["payload"]["status"] != "started"]; err = json.dumps(runs[-1])[:500] if runs and runs[-1]["status"] != "completed" else ""
        if why == "no request": err = err or s.tui.out[-600:].decode("utf-8", "replace")
        return ("" if why == "done" else why) or ("error" if err else ""), err, secs
    def compactions(s): return sum(x.get("type") == "compaction" for x in s.journal())
    def close(s):
        s.tui and s.tui.close(); s.events = [{k: str(v)[:3000] for k, v in x.items()} for x in s.journal() if x.get("type") in ("compaction", "run_lifecycle", "error")]; s.stderr = (s.root / "err").read_text(errors="replace")[-500:] if (s.root / "err").exists() else ""; shutil.rmtree(s.root, ignore_errors=True)


flat = lambda s: re.sub(r"[^a-z0-9]+", " ", re.sub(r"(?<=\d)[,\u202f\u00a0](?=\d{3}(?!\d))", "", s.lower())).strip(); holds = lambda s, v: f" {flat(v)} " in f" {flat(s)} "
is_main = lambda K, r: bool(K.blobs[r["tools"]])
def last_text(K, rs): return next((r["text"] for r in reversed(rs) if is_main(K, r) and r["text"].strip()), "")
def dropped(K):
    """Requests whose prompt lost earlier messages of the request before: the same measure for both programs."""
    out, prev = [], None
    for r in K.reqs:
        if not is_main(K, r) or r.get("http") not in (None, 200): continue
        here = [h for h in r["msgs"] if K.blobs[h]["role"] != "system"]
        if prev is not None and sum(h not in here for h in prev) >= 2: out.append(r["n"])
        prev = here
    return out
def one(arm, task, seed):
    K = BOX[0] = rec.Rec(); SEED[0] = seed * 100 + ALL.index(task) + 50 * arm.endswith(".2"); ALLOWED[0] = 0; P = (Studio if arm.startswith("studio") else Mimir)(arm.split(".")[0], f"V-{arm}-{task}-{CTX}-{int(THINKING)}-{seed}-{os.urandom(3).hex()}"); t0 = time.time(); turns = []; right = n = 0; miss = []; why = err = ""
    def write(files):
        for f, x in files.items(): (P.dir / f).parent.mkdir(parents=True, exist_ok=True); (P.dir / f).write_text(x)
    if task == "long":
        files, script, rule = long_chat.plan(seed, CTX); write(files); left = a.limit * 5
        for kind, text, want in script:
            if left < 20: turns.append(dict(kind=kind, skipped=True, right=0, n=len(want), miss=[w[0] for w in want], comp=P.compactions())); continue
            before = P.compactions(); i = len(K.reqs); w, e, s = P.ask(text, min(a.limit, left)); left -= s; said = last_text(K, K.reqs[i:]) if w != "no request" else ""; bad = [l for l, v in want if not holds(said, v)]
            turns.append(dict(kind=kind, right=len(want) - len(bad), n=len(want), miss=bad, comp=before, comp_after=P.compactions(), rule=said.strip().splitlines()[-1].strip(" `*") == rule if said.strip() else False, why=w, err=e, s=round(s, 1), reqs=len(K.reqs) - i, said=said[-500:])); why = why or w; err = err or e
        asked = [t for t in turns if t["kind"] in ("ask", "final")]; right, n, miss = sum(t["right"] for t in asked), sum(t["n"] for t in asked), [m for t in asked for m in t["miss"]]
    elif task == "probe":
        write({"note.txt": "maple\n"}); why, err, s = (P.ask if arm.startswith("studio") else P.once)("Read the file note.txt in the current working folder, list the files there with a shell command, and reply with the word that note.txt holds.", 300); right, n = int("maple" in last_text(K, K.reqs).lower()), 1
    else:
        if task.startswith("r_"): prompt = mtasks.make(task[2:], str(P.dir), seed); check = mtasks.TASKS[task[2:]][2]; score = lambda x, d: (lambda ok, note: (int(ok), 1, [] if ok else [str(note)[:200]]))(*check(d, x))
        else: prompt, files, score = make(task, seed); write(files)
        why, err, s = (P.ask if arm.startswith("studio") else P.once)(prompt, a.limit)
        try: right, n, miss = score(last_text(K, K.reqs), str(P.dir))
        except Exception as e: err += " SCORE " + repr(e)[:200]
    secs = sum(t.get("s", 0) for t in turns) if turns else s; comp = P.compactions(); made = {str(f.relative_to(P.dir)): f.read_text(errors="replace")[:3000] for f in sorted(P.dir.rglob("*")) if f.is_file() and f.suffix in (".py", ".txt") and len(f.relative_to(P.dir).parts) < 3 and f.stat().st_size < 60000 and not str(f.relative_to(P.dir)).startswith(("inbox", "parts", "reports"))} if n and right < n and task in ("fix8", "correction", "r_lib") else {}
    P.close(); main = [r for r in K.reqs if is_main(K, r)]; side = [r for r in K.reqs if not is_main(K, r)]; g = lambda rs, x: sum((r.get("timings") or {}).get(x) or 0 for r in rs); calls = [json.dumps(c) for r in main for c in r["calls"].values()]
    row = dict(model=file, think=THINKING, ctx=CTX, arm=arm, task=task, seed=seed, right=right, n=n, miss=miss, secs=round(secs, 1), why=why, err=err[:600], requests=len(main), side=len(side), calls=len(calls), again=len(calls) - len(set(calls)), comp=comp, drops=len(dropped(K)), read=g(K.reqs, "prompt_n"), cached=g(K.reqs, "cache_n"), wrote=g(K.reqs, "predicted_n"), read_s=round(g(K.reqs, "prompt_ms") / 1000, 1), write_s=round(g(K.reqs, "predicted_ms") / 1000, 1), side_read=g(side, "prompt_n"), side_wrote=g(side, "predicted_n"), side_s=round((g(side, "prompt_ms") + g(side, "predicted_ms")) / 1000, 1), refused=sum(1 for r in K.reqs if r.get("http") not in (None, 200) or r["error"]), errors=list({r["error"][:200] for r in K.reqs if r["error"]})[:3], cut=sum(r["finish"] == "length" for r in main), empty=sum(not r["text"].strip() and not r["calls"] and r["finish"] == "stop" for r in main), first=(g(main[:1], "prompt_n") + g(main[:1], "cache_n")), top=max([(r.get("timings") or {}).get("prompt_n", 0) + (r.get("timings") or {}).get("cache_n", 0) for r in main] or [0]), allowed=ALLOWED[0], turns=turns, answer=last_text(K, K.reqs)[-700:])
    d = a.out.parent / f"recs_{a.state}"; d.mkdir(exist_ok=True); f = d / f"{file[:14]}_{int(THINKING)}_{CTX}_{task}_{seed}_{arm}.json"; K.save(f, row=row, events=P.events, made=made, stderr=getattr(P, "stderr", "")); z = gzip.compress(f.read_bytes()); f.unlink(); Path(str(f) + ".gz").write_bytes(z); return row


ALL = ["probe", "long", "r_log", "r_sum", "correction", "lists10", "six_reports", "fix8", "r_lib", "trail12", "trail40", "six_commands"]; ARMS = a.arms.split(",")
for arm in ["studio"] + [x for x in ARMS if not x.startswith("studio")]:  # one small run each first: Studio's request gives the sampling for both
    row = one(arm, "probe", 1); print("ROW", json.dumps({**row, "turns": 0}), flush=True)
    if arm == "studio": own = BOX[0].reqs[0]["params"]; SHARED.update({k: own[k] for k in ("temperature", "top_p", "top_k", "min_p", "typical_p", "repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty", "samplers") if k in own}); KWARGS.update(own.get("chat_template_kwargs") or {}); print("FLAGS SHARED", json.dumps(SHARED), "PARAMS", json.dumps(own)[:900], flush=True)
    else: print("FLAGS MIMIR ASKED", json.dumps(BOX[0].reqs[0].get("asked") if BOX[0].reqs else None), "SENT", json.dumps(BOX[0].reqs[0]["params"] if BOX[0].reqs else None)[:700], flush=True)
    print("FLAGS PROBE", arm, "tools", [t["function"]["name"] for t in BOX[0].blobs[BOX[0].reqs[0]["tools"]]] if BOX[0].reqs else None, "first request", row["first"], "right", row["right"], row["why"], row["err"][:200], flush=True)
    if proc.poll() is not None: print("FATAL server ended", flush=True); os._exit(3)
for i, seed in enumerate(map(int, SEEDS.split(","))):
    for k, task in enumerate(TASKS.split("/")):
        for arm in ARMS[(seed + k) % len(ARMS):] + ARMS[:(seed + k) % len(ARMS)]:
            if time.time() > STOP_AT - 60: print("BUDGET at", arm, task, seed, flush=True); continue
            try: row = one(arm, task, seed)
            except Exception as e:
                import traceback; print("ERR", arm, task, seed, repr(e)[:300], traceback.format_exc()[-1500:].replace("\n", " | "), flush=True); continue
            with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print("ROW", json.dumps({**row, "answer": row["answer"][-150:], "turns": [[t["kind"], t["right"], t["n"], t["comp"]] for t in row["turns"]]}, ensure_ascii=False), flush=True)
            if b._process_env[0].poll() is not None: print("FATAL server ended", flush=True); os._exit(3)
b.unload_model(); os._exit(0)
