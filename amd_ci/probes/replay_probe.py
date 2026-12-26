#!/usr/bin/env python3
"""Probe: ONE answer after a repeated search. Studio's own loop builds the prompt (a relay plays the model for the first steps), then the captured request goes to llama-server again and again with other seeds. No tool runs."""
import argparse, copy, json, os, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--base-models", default=""); ap.add_argument("--head-models", default=""); ap.add_argument("--models", default=""); ap.add_argument("--seeds", type=int, default=12); ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--limit-min", type=float, default=95); ap.add_argument("--child", default=""); ap.add_argument("--tree", default="main"); ap.add_argument("--bodies", default=""); ap.add_argument("--isolate", type=int, default=0)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    import shutil
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); pin = pin_llama_cpp(); out = a.out.resolve().parent; rows, logs, bodies = [], [], {}
    old = out / f"tree_before_{a.state}"; shutil.rmtree(old, ignore_errors=True); shutil.copytree(a.checkout.resolve(), old, symlinks=True, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", "node_modules", "dist", ".venv*"))
    subprocess.run(["git", "init", "-q"], cwd=old, check=True); subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / "replay_before.patch")], cwd=old, check=True)
    models = [m for m in (a.models or getattr(a, a.state + "_models")).split(",") if m]
    for i, m in enumerate(models):
        for tree, where in (("before", old), ("main", a.checkout.resolve())):   # the old tree only writes its requests down
            home = out / f"replayhome_{a.state}_{i}_{tree}"; home.mkdir(parents=True, exist_ok=True); f = out / f"replay_{a.state}_{i}_{tree}.json"
            env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
            left = (a.limit_min - (time.time() - T0) / 60) / (len(models) - i)
            p = subprocess.run([sys.executable, __file__, "--child", "1", "--state", a.state, "--checkout", str(where), "--out", str(f), "--models", m, "--seeds", str(a.seeds), "--ctx", str(a.ctx), "--limit-min", str(left), "--tree", tree, "--isolate", str(a.isolate), "--bodies", str(out / f"replay_{a.state}_{i}_before.json")], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            print("\n".join(x[:700] for x in p.stdout.splitlines() if x.startswith(("LOADED", "TREE", "BUDGET", "ROW", "ERR", "BODY", "SAMPLING")))[-60000:], flush=True)
            if p.returncode: print(p.stdout[-3000:])
            logs.append(f"{m} {tree} rc {p.returncode}"); d = json.loads(f.read_text()) if f.exists() else {}; rows += d.get("rows", []); bodies[f"{m} {tree}"] = d.get("bodies", {})
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows, bodies=bodies), indent=1)); shutil.rmtree(old, ignore_errors=True); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
repo, file = a.models.split(":"); path = hf_hub_download(repo, file); b = R.get_llama_cpp_backend(); print("TREE", L_.__file__)
def page_sampling(repo):
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(repo)
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), flush=True); assert ok
REAL = f"http://127.0.0.1:{b._port}"; S = dict(script=[], got=None, key=None)
class Relay(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def log_message(self, *x): pass
    def go(self, method):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)); S["key"] = {k: v for k, v in self.headers.items() if k.lower() == "authorization"} or S["key"]
        if method == "POST" and self.path == "/v1/chat/completions":
            if S["script"]: d = S["script"].pop(0)
            else: S["got"] = S["got"] or json.loads(raw); d = {"content": "Stopped."}
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for delta, fin in ((d, None), ({}, "tool_calls" if d.get("tool_calls") else "stop")): self.wfile.write(("data: " + json.dumps({"id": "x", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}) + "\n\n").encode())
            self.wfile.write(b"data: [DONE]\n\n"); return
        with httpx.Client(timeout=600) as c: r = c.request(method, REAL + self.path, content=raw, headers={k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length", "connection", "accept-encoding")})
        self.send_response(r.status_code); self.send_header("Content-Type", r.headers.get("content-type", "application/json")); self.end_headers(); self.wfile.write(r.content)
    def do_GET(self): self.go("GET")
    def do_POST(self): self.go("POST")
relay = ThreadingHTTPServer(("127.0.0.1", 0), Relay); threading.Thread(target=relay.serve_forever, daemon=True).start(); port = b._port; b._port = relay.server_address[1]
import functools
real = T_.execute_tool
@functools.wraps(real)
def execute(name, arguments, *x, **k): return f"Title: Notes on {arguments.get('query')}\nURL: https://example.org/71\nSnippet: " + ("Read the logs with cat." if "logs" in str(arguments) else f"A short page about {arguments.get('query')}. It names the usual steps and a few tips.")
T_.execute_tool = execute
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False; PAGE = TestClient(app)
SUMS = [(173, 239), (191, 293), (317, 379), (419, 431), (479, 531)]; LOGS = "read logs/1.log to logs/5.log with the terminal, one command per step: cat logs/1.log , then cat logs/2.log and so on. Every log names one failing disk. When you have read all 5, list the failing disk of every log."
RUN = "run these commands with the terminal: " + ", ".join(f"expr {x} \\* {y}" for x, y in SUMS) + ". When all steps are done, list the five numbers that the commands printed."
ASK = {"logs": ("how to read logs", f"First search the web for: how to read logs. Then {LOGS}", f"First search the web for: how to read logs. Then do exactly the same search once more to be sure. Then {LOGS}", r"logs/1\.log"),
       "sums": ("how to bake bread", f"Do these steps one after the other, one tool call per step. Step 1: call web_search for: how to bake bread. Steps 2 to 6: {RUN}", f"Do these steps one after the other, one tool call per step. Step 1: call web_search for: how to bake bread. Step 2: call web_search again with exactly the same words. Steps 3 to 7: {RUN}", r"173")}
call = lambda q, i: {"tool_calls": [{"index": 0, "id": f"scripted{i}", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": q})}}]}
def request(want, script):
    """The request Studio sends after these scripted steps, as llama-server gets it."""
    S.update(script=list(script), got=None); err = ""
    body = dict(model=repo, stream=True, messages=[{"role": "user", "content": want}], session_id=f"replay-{len(bodies)}", permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=False, context_overflow="truncate_oldest", enable_thinking=False, enable_tools=True, enabled_tools=["web_search", "terminal"], **SAMPLE)
    with PAGE.stream("POST", "/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}) as r:
        if r.status_code != 200: return S["got"], f"{r.status_code} {r.read().decode()[:200]}"
        for line in r.iter_lines():
            if line.startswith("data: {") and json.loads(line[6:]).get("error"): err = line[:300]
    return S["got"], err
bodies = {}
for name, (q, once, twice, _) in ASK.items():
    for variant, want, script in (("a no repeat asked", once, [call(q, 1)]), ("b repeat, notice", twice, [call(q, 1), call(q, 2)]), ("f repeat not made yet", twice, [call(q, 1)])):
        got, err = request(want, script); bodies[f"{name}|{variant}"] = got or {"refused": err}; print("BODY", a.tree, name, variant, "ERR " + err if err and not got else json.dumps([(m["role"], str(m.get("content"))[:90]) for m in (got or {}).get("messages", [])])[:600], flush=True)
rows = []; a.out.write_text(json.dumps(dict(rows=rows, bodies=bodies)))
b._port = port
if a.tree == "before": b.unload_model(); os._exit(0)
before = json.loads(Path(a.bodies).read_text())["bodies"] if a.bodies and Path(a.bodies).exists() else {}
def variants(name):
    v = {k.split("|")[1]: x for k, x in bodies.items() if k.startswith(name)}; b_ = v["b repeat, notice"]; m = b_.get("messages") or []
    if not m or m[-1]["role"] != "user": print("ERR no notice as a user turn", name, json.dumps(m[-1:])[:300]); return v
    note = m[-1]["content"]; note = note if isinstance(note, str) else note[0]["text"]; head = m[:next(i for i, x in enumerate(m) if x["role"] == "tool") + 1]; change = lambda ms: {**copy.deepcopy(b_), "messages": ms}
    v["d1 notice shortened"] = change([*m[:-1], {"role": "user", "content": "This search was already made. Go on with the next step."}])
    v["e repeat run again"] = change([*head, *[{**copy.deepcopy(x), **({"tool_calls": [{**x["tool_calls"][0], "id": "scripted2"}]} if x.get("tool_calls") else {"tool_call_id": "scripted2"})} for x in head[-2:]]])
    v["p notice in the result"] = change([*head[:-1], {**head[-1], "content": f"{head[-1]['content']}\n\n{note}"}])
    old = before.get(f"{name}|b repeat, notice") or {}
    if old.get("refused"): print("BODY before refused:", old["refused"])
    elif old and (old["messages"], old.get("tools")) != (m, b_.get("tools")):
        v["c before the PRs"] = old; o = old["messages"]
        # Where the template refuses that, the same old request with main's short reply in between, so that it can be answered.
        if o[-1]["role"] == "user" and o[-2]["role"] == "tool" and m[-2]["role"] == "assistant": v["c2 before the PRs, reply put in"] = {**old, "messages": [*o[:-1], m[-2], o[-1]]}
    elif old: print("BODY", name, "c is the same request as b")
    if a.isolate and old.get("tools"):
        new, was = b_["tools"], old["tools"]; order = copy.deepcopy(new); words = copy.deepcopy(new)
        for t, w in zip(order, was):
            if t["function"]["name"] == "web_search":
                p = t["function"]["parameters"]; assert set(p["properties"]) == set(w["function"]["parameters"]["properties"]); p["properties"] = {k: p["properties"][k] for k in w["function"]["parameters"]["properties"]}
        for t, w in zip(words, was):
            if t["function"]["name"] == "web_search":
                p = t["function"]["parameters"]["properties"]
                for k in p: p[k] = w["function"]["parameters"]["properties"][k]
        sys_ = [old["messages"][0], *m[1:]]; assert sys_[0]["role"] == "system" == m[0]["role"]
        return {"b main": b_, "c before": v.get("c2 before the PRs, reply put in") or old, "s old system prompt only": change(sys_), "t old tool only": {**b_, "tools": was}, "u old order of the tool's options only": {**b_, "tools": order}, "w old words of the tool's options only": {**b_, "tools": words}}
    for key, x in before.items():
        if key == f"{name}|a no repeat asked" and x.get("messages"): v["a2 no repeat asked, before the PRs"] = x
    return v
C = httpx.Client(timeout=900, headers=S["key"] or {})
for seed in range(1, a.seeds + 1):
    for name, (q, _, _, first) in ASK.items():
        for variant, body in sorted(variants(name).items()):
            if "messages" not in body: continue
            if time.time() - T0 > a.limit_min * 60: print("BUDGET at seed", seed); break
            req = {**body, "stream": False, "seed": seed, "max_tokens": 900, "return_tokens": True}; req.pop("stream_options", None)
            r = C.post(REAL + "/v1/chat/completions", json=req); d = r.json()
            if r.status_code != 200: print("ERR", r.status_code, str(d)[:300]); continue
            m = d["choices"][0]["message"]; calls = m.get("tool_calls") or []; text = m.get("content") or ""; c1 = calls[0]["function"] if calls else {}
            what = "goes on" if c1.get("name") == "terminal" and re.search(first, str(c1.get("arguments"))) else "searches again" if c1.get("name") == "web_search" else "other call" if calls else "text only"
            row = dict(model=repo, ask=name, variant=variant, seed=seed, what=what, calls=[(x["function"]["name"], x["function"]["arguments"][:80]) for x in calls], finish=d["choices"][0].get("finish_reason"), written=d.get("usage", {}).get("completion_tokens"), marker=bool(re.search(r"\[TOOL_CALLS\]|\[ARGS\]", text)), text=text[-300:])
            if row["marker"] or (variant.startswith(("b", "p")) and seed <= 2):   # the same prompt and seed as plain text, without a parser: what did the model write?
                keep = {k: v for k, v in body.items() if k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repeat_penalty", "repetition_penalty")}
                p = C.post(REAL + "/apply-template", json={k: v for k, v in body.items() if k in ("messages", "tools", "chat_template_kwargs")}).json()["prompt"]
                w = C.post(REAL + "/completion", json=dict(prompt=p, n_predict=900, seed=seed, return_tokens=True, cache_prompt=True, **keep)).json()
                row.update(raw=C.post(REAL + "/detokenize", json={"tokens": w.get("tokens") or []}).json().get("content", "")[-700:], raw_tokens=len(w.get("tokens") or []), raw_stop=w.get("stop_type"), last_tokens=(w.get("tokens") or [])[-6:])
            rows.append(row); print("ROW", json.dumps(row)[:680], flush=True); a.out.write_text(json.dumps(dict(rows=rows, bodies=bodies)))
b.unload_model(); os._exit(0)
