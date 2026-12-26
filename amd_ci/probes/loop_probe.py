#!/usr/bin/env python3
"""Probe: a notice in the middle of a tool run, through THIS checkout's own tool loop and a real model. A small relay before llama-server answers ONE request itself (a repeated call, an unknown tool, or an announcement); all else is the model's."""
import argparse, collections, json, os, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--ctx", type=int, default=32768); ap.add_argument("--think", default="0,1"); ap.add_argument("--reads", type=int, default=8); ap.add_argument("--at", type=int, default=5); ap.add_argument("--child", default=""); ap.add_argument("--limit-min", type=float, default=60); ap.add_argument("--base-arms", default=""); ap.add_argument("--head-arms", default=""); ap.add_argument("--arm", default=""); ap.add_argument("--only", default=""); ap.add_argument("--temp", type=float, default=-1); ap.add_argument("--inject", default="")
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); rows = []; logs = []; pin = pin_llama_cpp(); n = len(a.models.split(","))
    def tree(name):
        """This checkout with the patch of that arm on it, in a copy of its own."""
        if not name: return a.checkout.resolve()
        to = a.out.resolve().parent.parent / f"tree_{name}"; import shutil
        shutil.copytree(a.checkout.resolve(), to, symlinks=True, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", "node_modules", "dist", ".venv*"))
        subprocess.run(["git", "init", "-q"], cwd=to, check=True); subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / f"arm_{name}.patch")], cwd=to, check=True); return to
    # REPO:FILE[:SEEDS[:arms|-[:CTX]]]; the arms are "" (this state's own tree) and the names in --base-arms / --head-arms
    names = [x for x in getattr(a, a.state + "_arms").split(",") if x]; todo = []
    for spec in a.models.split(","):
        repo_, file_, *more = spec.split(":"); todo += [(f"{repo_}:{file_}", more[0] if more else str(a.seeds), arm, int((more[2:] or [a.ctx])[0])) for arm in ["", *(names if more[1:2] == ["arms"] else [])]]
    trees = {arm: tree(arm) for arm in {x[2] for x in todo}}; n = len(todo)
    for i, (m, seeds_, arm, ctx_) in enumerate(todo):
        home = a.out.resolve().parent / f"loophome_{a.state}_{i}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        f = a.out.resolve().parent / f"loop_{a.state}_{i}.json"; left = (a.limit_min - (time.time() - T0) / 60) / (n - i); own = dict(temp=a.temp, only=a.only, inject=a.inject, state=a.state, checkout=trees[arm], seeds=seeds_, ctx=ctx_, think=a.think, reads=a.reads if ctx_ > 8192 else min(a.reads, 5), at=a.at if ctx_ > 8192 else min(a.at, 3), arm=arm or a.state)
        cmd = [sys.executable, __file__, "--child", "1", "--out", str(f), "--models", m, "--limit-min", str(left)] + [x for k, v in own.items() for x in ("--" + k, str(v)) if v != ""]
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(x[:600] for x in p.stdout.splitlines() if x.startswith(("LOADED", "TREE", "BUDGET", "ROW", "ERR", "TALK", "LIST", "SAMPLING")))[-60000:], flush=True)
        if p.returncode: print(p.stdout[-3000:])
        logs.append(f"{m} {ctx_} {arm or a.state} rc {p.returncode}"); rows += json.loads(f.read_text()) if f.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows), indent=1)); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
repo, file = a.models.split(":"); path = hf_hub_download(repo, file); rows = []; b = R.get_llama_cpp_backend(); print("TREE", L_.__file__)
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), flush=True); assert ok
def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)
    print("SAMPLING", repo, s, flush=True); return s
SAMPLE = {t: dict(temperature=a.temp) if a.temp >= 0 else page_sampling(repo, t) for t in (False, True)}
REAL = b._port; S = dict(n=0, at=-1, step=None, seen=[], place=None, repeat=False)
RAW = []
class Relay(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *x): pass
    def go(self, method):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)); chat = method == "POST" and self.path == "/v1/chat/completions"
        if chat:
            S["n"] += 1; msgs = json.loads(body).get("messages") or []
            if S["at"] < 0 and sum(m.get("role") == "tool" for m in msgs) >= a.at:
                S["at"] = S["n"]
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers(); d = S["step"]
                if S["repeat"]:
                    own = [c["function"]["arguments"] for x in msgs for c in x.get("tool_calls") or [] if c["function"]["name"] == "web_search"]
                    if own: d = call("web_search", json.loads(own[-1]) if isinstance(own[-1], str) else own[-1])
                for delta, fin in ((d, None), ({}, "tool_calls" if d.get("tool_calls") else "stop")): self.wfile.write(("data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}) + "\n\n").encode())
                self.wfile.write(b"data: [DONE]\n\n"); return
        if chat and S["at"] > 0 and S["n"] == S["at"] + 1:
            t = str(msgs[-1].get("content")); S["place"] = msgs[-1]["role"] if re.search(r"was not executed|earlier request to call|enabled tools|[Tt]ool '|not (?:a )?available|unknown", t) else "none:" + msgs[-1]["role"] + ":" + t[-160:]
        head = {k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}
        with httpx.Client(timeout=900) as c, c.stream(method, f"http://127.0.0.1:{REAL}{self.path}", content=body, headers=head) as r:
            self.send_response(r.status_code); self.send_header("Content-Type", r.headers.get("content-type", "application/json")); self.end_headers(); tail = b""
            full = []
            try:
                for x in r.iter_raw(): self.wfile.write(x); self.wfile.flush(); tail = (tail + x)[-8000:]; full.append(x)
            except (BrokenPipeError, ConnectionResetError): RAW.append((json.loads(body), b"".join(full).decode("utf-8", "replace"), "closed by Studio")) if chat else None; return
            if chat: RAW.append((json.loads(body), b"".join(full).decode("utf-8", "replace"), "to the end"))
        if chat:
            v = [re.findall(rf'"{k}":\s*([\d.]+)'.encode(), tail) for k in ("cache_n", "prompt_n", "prompt_ms")]
            S["seen"].append((S["n"], *[float((x or [b"-1"])[-1]) for x in v]))
    def do_GET(self): self.go("GET")
    def do_POST(self): self.go("POST")
relay = ThreadingHTTPServer(("127.0.0.1", 0), Relay); threading.Thread(target=relay.serve_forever, daemon=True).start(); b._port = relay.server_address[1]
code = lambda k, s: f"Q{(k * 7919 + s * 131 + 1234) % 9000 + 1000}"
def log(k, s): return "\n".join([f"2026-12-20 04:{i // 60:02}:{i % 60:02} job-{k} worker finished step {i * 7 + k} without errors" for i in range(20)] + [f"ALERT disk {code(k, s)} is failing"])
TOOLS = [t for t in T_.ALL_TOOLS if t["function"]["name"] in ("terminal", "web_search")]; now = [0]; word = lambda q: "K" + str(sum(ord(c) * (i + 3) for i, c in enumerate(q.lower().strip())) % 9000 + 1000)
real = T_.execute_tool
import functools
@functools.wraps(real)
def execute(name, arguments, *x, **k):
    m = re.search(r"(\d+)\.log", str(arguments)); q = str(arguments.get("query") or "")
    if name == "web_search" and "bread" in q and a.only != "talk": now.append(q); return f"Title: {q}\nURL: https://example.org/{word(q)}\nSnippet: The code word of this page about {q} is {word(q)}."
    if name == "web_search": return f"Title: Notes on {q}\nURL: https://example.org/{abs(hash(q)) % 99}\nSnippet: Read the logs with cat."
    if e_ := re.findall(r"expr (\d+) \\?\*? ?'?\*?'? ?(\d+)", str(arguments.get("command") or "")): return "\n".join(str(int(x_) * int(y_)) for x_, y_ in e_)
    return "\n".join(log(int(i), now[0]) for i in dict.fromkeys(re.findall(r"(\d+)\.log", str(arguments)))) if m else "Error: only cat logs/N.log is possible here."
T_.execute_tool = execute
call = lambda name, args: {"tool_calls": [{"index": 0, "id": "scripted1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
# The search is repeated, as a shell command may run again.
STEPS = {"the same search again": call("web_search", {"query": "how to read logs"}), "an unknown tool": call("open_file", {"path": "logs/5.log"}), "a call only announced": {"content": "I will now read the next log file."}}
for seed in range(1, a.seeds + 1 if a.only not in ("talk", "list", "stepwise") else 1):
    for think in map(int, a.think.split(",")):
        if think and not getattr(b, "_supports_reasoning", False): continue
        for case, step in [x for x in STEPS.items() if not a.inject or any(y in x[0] for y in a.inject.split(","))]:
            if time.time() - T0 > a.limit_min * 60: print("BUDGET at seed", seed); break
            now[0] = seed; S.update(n=0, at=-1, step=step, seen=[], place=None, repeat="search" in case); answer, calls, err = "", 0, ""; stop = threading.Event(); timer = threading.Timer(400, stop.set); timer.start(); t0 = time.time()
            ask = f"First search the web once for: how to read logs. Then read logs/1.log to logs/{a.reads}.log with the terminal, one command per step: cat logs/1.log , then cat logs/2.log and so on. Every log names one failing disk. When you have read all {a.reads}, list the failing disk of every log."
            try:
                for e in b.generate_chat_completion_with_tools(messages=[{"role": "user", "content": ask}], tools=TOOLS, session_id=f"loop-{seed}-{think}-{case[:9]}", **SAMPLE[bool(think)], seed=seed, max_tool_iterations=40, permission_mode="off", bypass_permissions=True, enable_thinking=bool(think), nudge_tool_calls=True, context_overflow="truncate_oldest", cancel_event=stop):
                    if e.get("type") == "content": answer = e.get("text") or ""
                    elif e.get("type") == "tool_end": calls += 1
            except Exception as x: err = repr(x)[:300]; print("ERR", err)
            timer.cancel(); after = next((x for x in S["seen"] if 0 < S["at"] < x[0]), None); before = [x for x in S["seen"] if x[0] < S["at"]][-1:]
            rows.append(dict(arm=a.arm, ctx=a.ctx, model=repo, case=case, think=think, seed=seed, right=sum(code(k, seed) in answer for k in range(1, a.reads + 1)), of=a.reads, calls=calls, rounds=S["n"], hit=S["at"] > 0, place=S["place"], held=int(before[0][1] + before[0][2]) if before else None, kept=int(after[1]) if after else None, read=int(after[2]) if after else None, read_ms=after[3] if after else None, read_all=int(sum(x[2] for x in S["seen"])), secs=round(time.time() - t0, 1), stopped=stop.is_set(), error=err, answer=answer[-300:])); print("ROW", json.dumps(rows[-1])[:560], flush=True); a.out.write_text(json.dumps(rows))
RECORD = os.environ.get("PROBE_RECORD"); RELAY = b._port; b._port = REAL
if RECORD: a.at = 10**6; b._port = RELAY   # every request passes the relay, which only writes it down
def streamed(raw):
    """What llama-server sent: text, calls, finish reason, tokens written."""
    text, calls, fin, n, last = "", {}, None, None, None
    for line in raw.splitlines():
        if not line.startswith("data: {"): continue
        d = json.loads(line[6:]); last = d if d.get("error") else last; n = (d.get("timings") or {}).get("predicted_n", n); n = (d.get("usage") or {}).get("completion_tokens", n)
        for c in d.get("choices") or []:
            t = c.get("delta") or {}; text += t.get("content") or ""; fin = c.get("finish_reason") or fin
            for x in t.get("tool_calls") or []: y = calls.setdefault(x["index"], ["", ""]); f = x.get("function") or {}; y[0] += f.get("name") or ""; y[1] += f.get("arguments") or ""
    return dict(text=text, calls=list(calls.values()), finish=fin, written=n, error=last)
def plain(req):
    """The same prompt and seed without a parser: every token the model writes."""
    with httpx.Client(timeout=900, headers=getattr(b, "_auth_headers", None) or {}) as c:
        at = f"http://127.0.0.1:{REAL}"; q = c.post(at + "/apply-template", json={k: v for k, v in req.items() if k in ("messages", "tools", "chat_template_kwargs", "tool_choice")}).json()["prompt"]
        w = c.post(at + "/completion", json=dict(prompt=q, n_predict=900, return_tokens=True, cache_prompt=True, **{k: v for k, v in req.items() if k in ("seed", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty")})).json(); t = w.get("tokens") or []
        return dict(raw=c.post(at + "/detokenize", json={"tokens": t}).json().get("content", ""), tokens=len(t), last=t[-8:], stop=w.get("stop_type"), prompt_end=q[-300:])
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False; C = TestClient(app)
ASKS = ["Search the web for the best flour for bread. Then do exactly the same search once more, as a second step, and tell me whether both results are the same.", "What did I ask you to search for?", "Write one sentence about bread."]
if os.environ.get("PROBE_ASK"): ASKS[0] = os.environ["PROBE_ASK"]
def ask(hist, seed, tid):
    """One turn as the page sends it; what the page would keep of it goes into hist, also when the turn fails."""
    out, cur, args, err = [], "", {}, ""
    body = dict(model=repo, stream=True, messages=[dict(m) for m in hist], session_id=tid, permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=False, context_overflow="truncate_oldest", enable_thinking=False, enable_tools=True, enabled_tools=["web_search", "terminal"], **SAMPLE[False], seed=seed)
    if os.environ.get("PROBE_MAX"): body["max_tool_calls_per_message"] = int(os.environ["PROBE_MAX"])
    with C.stream("POST", "/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}) as r:
        if r.status_code != 200: return f"{r.status_code} {r.read().decode()[:200]}", ""
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]": continue
            e = json.loads(line[6:])
            if e.get("error"): err = str(e["error"])[:200]
            if e.get("type") == "tool_start": args[e["tool_call_id"]] = e.get("arguments") or {}
            elif e.get("type") == "tool_end":
                i = e["tool_call_id"]; out += [{"role": "assistant", "content": cur.strip() or None, "tool_calls": [{"id": i, "type": "function", "function": {"name": e["tool_name"], "arguments": json.dumps(args.get(i, {}))}}]}, {"role": "tool", "tool_call_id": i, "name": e["tool_name"], "content": str(e.get("result") or "") or "(no output)"}]; cur = ""
            for c in e.get("choices") or []: cur += (c.get("delta") or {}).get("content") or ""
    if cur.strip(): out.append({"role": "assistant", "content": cur.strip()})
    hist += out; return err, cur.strip()
LIST = ["rye bread", "spelt bread", "corn bread", "oat bread"]; WANT = "Call web_search five times, one call per step, with exactly these words: 1. rye bread 2. rye bread 3. spelt bread 4. corn bread 5. oat bread. After the last search, list the code word that each search found."
for seed in range(1, a.seeds + 1 if a.only != "talk" else 1):
    if a.only == "stepwise": break
    del now[1:]; hist = [{"role": "user", "content": WANT}]; err, said = ask(hist, seed, f"list-{seed}"); made = [q.lower().strip() for q in now[1:]]
    rows.append(dict(arm=a.arm, ctx=a.ctx, model=repo, case="list", seed=seed, made=made, searches=sum(x in made for x in LIST), right=sum(word(x) in said for x in LIST), of=len(LIST), repeated=any("already" in str(m.get("content")) or "earlier request" in str(m.get("content")) for m in hist if m["role"] == "tool"), error=err, said=said[-500:])); print("LIST", json.dumps(rows[-1])[:900], flush=True); a.out.write_text(json.dumps(rows))
SUMS = [(173, 239), (191, 293), (317, 379), (419, 431), (479, 531)]
STEPWISE = {"sums": ("Do these steps one after the other, one tool call per step. Step 1: call web_search for: how to bake bread. Step 2: call web_search again with exactly the same words. Steps 3 to 7: run these commands with the terminal: " + ", ".join(f"expr {x} \\* {y}" for x, y in SUMS) + ". When all steps are done, list the five numbers that the commands printed.", lambda: [str(x * y) for x, y in SUMS]),
    "logs": (f"First search the web for: how to read logs. Then do exactly the same search once more to be sure. Then read logs/1.log to logs/5.log with the terminal, one command per step: cat logs/1.log , then cat logs/2.log and so on. Every log names one failing disk. When you have read all 5, list the failing disk of every log.", lambda: [code(k, now[0]) for k in range(1, 6)])}
if os.environ.get("PROBE_MAX"): STEPWISE = {
    "cats": ("Read logs/1.log, logs/2.log and logs/3.log with the terminal, one command per step. Say in one sentence what you do before each step. Then name the failing disk of every log.", lambda: [code(k, now[0]) for k in range(1, 4)]),
    "exprs": ("Run these three commands with the terminal, one after the other, and say before each one what it does: " + ", ".join(f"expr {x} \\* {y}" for x, y in SUMS[:3]) + ". Then list the three results.", lambda: [str(x * y) for x, y in SUMS[:3]])}
for seed in range(1, a.seeds + 1 if a.only == "stepwise" else 1):
    for case, (want, truth) in STEPWISE.items():
        now[0] = seed; RAW.clear(); hist = [{"role": "user", "content": want}]; err, said = ask(hist, seed, f"{case}-{seed}"); ran = [json.loads(c["function"]["arguments"]) for m in hist for c in m.get("tool_calls") or []]; seen = " ".join(str(m["content"]) for m in hist if m["role"] == "tool")
        rows.append(dict(arm=a.arm, ctx=a.ctx, model=repo, case=case, seed=seed, asked_for=sum(x in seen for x in truth()), right=sum(x in seen and x in said.replace(",", "") for x in truth()), of=5, calls=len(ran), noticed="already" in seen or "earlier request" in seen, asks=said.rstrip().endswith("?"), error=err, said=said[-600:], steps=[str(x)[:60] for x in ran])); print("LIST", json.dumps(rows[-1])[:900], flush=True); a.out.write_text(json.dumps(rows))
        if RECORD:
            rows[-1].update(said=said, hist=hist, requests=[dict(end=how, roles=[m["role"] for m in q["messages"]], last=q["messages"][-3:], tools=[t["function"]["name"] for t in q.get("tools") or []], choice=q.get("tool_choice"), **streamed(raw)) for q, raw, how in RAW])
            if RAW and seed == 1: rows[-1]["body"] = RAW[-1][0]
            for q, raw, _ in RAW[-1:]:
                try: rows[-1]["plain"] = plain(q)
                except Exception as x: rows[-1]["plain"] = repr(x)[:300]
            print("ROW", json.dumps([dict(tools=x["tools"], fin=x["finish"], n=x["written"], calls=x["calls"], end=x["text"][-60:]) for x in rows[-1]["requests"]])[:560], flush=True); a.out.write_text(json.dumps(rows))
for seed in range(1, a.seeds + 1 if a.only not in ("list", "stepwise") else 1):
    hist, done = [], []
    for text in ASKS:
        hist.append({"role": "user", "content": text}); err, said = ask(hist, seed, f"talk-{seed}"); done.append(dict(ok=not err and bool(said), error=err, said=said[:160], calls=sum(m["role"] == "tool" for m in hist)))
    rows.append(dict(arm=a.arm, ctx=a.ctx, model=repo, case="talk", seed=seed, finished=sum(x["ok"] for x in done), turns=done)); print("TALK", json.dumps(rows[-1])[:560], flush=True); a.out.write_text(json.dumps(rows))
b.unload_model(); os._exit(0)
