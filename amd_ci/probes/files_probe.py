#!/usr/bin/env python3
"""Probe: questions about files in the chat's folder, and repairs of small programs, on a real model through Studio's chat route as the page sends them. Arms are patches on the same tree."""
import argparse, json, os, re, shutil, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--ctx", default="32768"); ap.add_argument("--arms", default="main,a,ab,c"); ap.add_argument("--base-seeds", default=""); ap.add_argument("--head-seeds", default="1"); ap.add_argument("--tasks", default="docs"); ap.add_argument("--limit-min", type=float, default=100); ap.add_argument("--doc-limit", type=float, default=300); ap.add_argument("--code-limit", type=float, default=480); ap.add_argument("--child", default=""); ap.add_argument("--think", default="page"); ap.add_argument("--free", type=int, default=0)
a = ap.parse_args(); T0 = time.time(); seeds = [int(x) for x in (a.base_seeds if a.state == "base" else a.head_seeds).split(",") if x]
def pick(spec):
    import docs_tasks, fix_tasks
    out = []
    for x in spec.split(","): out += list(docs_tasks.T) if x == "docs" else list(docs_tasks.P) if x == "plain" else list(fix_tasks.TASKS) if x == "code" else [x]
    return out
if not a.child:
    from compact_model_eval import pin_llama_cpp
    rows, logs = [], []; work = a.out.resolve().parent
    if seeds:
        os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); pin = pin_llama_cpp(); arms = a.arms.split(","); trees = {}
        for x in arms:
            if x == "main": trees[x] = a.checkout; continue
            to = trees[x] = work / f"tree_{a.state}_{x}"; shutil.rmtree(to, ignore_errors=True); shutil.copytree(a.checkout, to, ignore=shutil.ignore_patterns(".git", "node_modules"), symlinks=True)
            subprocess.run(["git", "init", "-q"], cwd=to, check=True); subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / f"arm_{x}.patch")], cwd=to, check=True)
        # one seed at a time over all arms, so a run that ends early still has complete pairs
        todo = [(m, c, s, x) for s in seeds for c in a.ctx.split(",") for m in a.models.split(",") for x in arms]
        for i, (m, c, s, x) in enumerate(todo):
            left = a.limit_min - (time.time() - T0) / 60
            if left < 3 or (x == arms[0] and i and left < len(arms) * (time.time() - T0) / 60 / i * 0.9): logs.append(f"not run: {m} {c} seed {s}"); continue
            home = work / f"shome_{a.state}_{i}"; home.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
            f = work / f"files_{a.state}_{i}.json"
            p = subprocess.run([sys.executable, __file__, "--child", x, "--state", a.state, "--checkout", str(trees[x]), "--out", str(f), "--models", m, "--ctx", c, "--head-seeds", str(s), "--base-seeds", str(s), "--tasks", a.tasks, "--think", a.think, "--free", str(a.free), "--limit-min", str(left), "--doc-limit", str(a.doc_limit), "--code-limit", str(a.code_limit)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
            print("\n".join(l[:3100] if l.startswith("SYSTEM") else l[:420] for l in p.stdout.splitlines() if l.startswith(("LOADED", "SAMPLING", "TREE", "TOOLS", "SYSTEM", "ROW", "ERR", "BUDGET"))), flush=True)
            if p.returncode: print(p.stdout[-3500:], flush=True)
            logs.append(f"{m} {c} {x} seed {s} rc {p.returncode}"); rows += json.loads(f.read_text()) if f.exists() else []; a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows)))
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows))); sys.exit(0)
import docs_tasks, fix_tasks, long_write
long_write.TASKS.update(fix_tasks.TASKS)
a.ctx = int(a.ctx); B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx, uvicorn, socket
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
from state import tool_policy
from storage import studio_db
import routes.inference as R
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
tool_policy.needs_tool_confirmation = lambda **k: False   # nobody is there to click Allow, and this machine has no sandbox of its own
repo, file = a.models.split(":"); path = hf_hub_download(repo, file)
m = re.search(r"-00001-of-(\d+)\.gguf$", file)
for k in range(2, int(m[1]) + 1) if m else (): hf_hub_download(repo, file.replace("-00001-of-", f"-{k:05d}-of-"))
try: eye = hf_hub_download(repo, "mmproj-F16.gguf")
except Exception: eye = None
b = R.get_llama_cpp_backend(); print("TREE", L_.__file__, flush=True); assert str(a.checkout.resolve()) in L_.__file__
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, mmproj_path=eye, is_vision=bool(eye), n_ctx=a.ctx, n_parallel=1)); assert ok
think = bool(b.reasoning_default) if a.think == "page" else a.think == "on"
print("LOADED", repo, b._effective_context_length, "vision", b.is_vision, "think", think, "gpu", getattr(b, "_gpu_offload_active", None), flush=True)
def page_sampling():
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)
    print("SAMPLING", s, flush=True); return s
SAMPLE = page_sampling(); told, tools_seen, real, chunks = [], [], b._stream_with_retry, b._iter_text_cancellable
SEEN = []
def spy(client, url, payload, *x, **k):
    SEEN[:] = [json.dumps(m, ensure_ascii=False)[:600] for m in payload["messages"] if m["role"] in ("tool", "assistant") or m is payload["messages"][-1]][-4:]
    if not tools_seen: tools_seen.append([t["function"]["name"] for t in payload.get("tools") or []]); print("TOOLS", tools_seen[0], len(json.dumps(payload.get("tools"))), flush=True); sysm = next((m["content"] for m in payload["messages"] if m["role"] == "system"), ""); print("SYSTEM", len(sysm), json.dumps(sysm)[:3000], flush=True)
    return real(client, url, payload, *x, **k)
def heard(*x, **k):
    tail, found = "", None
    try:
        for t in chunks(*x, **k):
            tail = (tail + (t if isinstance(t, str) else t.decode("utf-8", "replace")))[-6000:]; v = [re.findall(rf'"{n}":\s*([\d.]+)', tail) for n in ("cache_n", "prompt_n", "prompt_ms", "predicted_n", "predicted_ms")]
            if v[1]: found = [float((y or ["0"])[-1]) for y in v]
            yield t
    finally: told.append(found or [0, 0, 0, 0, 0])
b._stream_with_retry = spy; b._iter_text_cancellable = heard
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False
s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")); threading.Thread(target=server.run, daemon=True).start()
while not server.started: time.sleep(0.2)
def ask(tid, text, seed, limit):
    # saved as the page saves it, or the chat-search tool and its tips are missing from the prompt
    studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "createdAt": 1}); studio_db.upsert_chat_message({"id": tid + "-u", "threadId": tid, "role": "user", "content": [{"type": "text", "text": text}], "createdAt": 2})
    told.clear(); t0 = time.time(); calls, order, said, err, end = {}, [], "", "", None
    body = dict(model=repo, stream=True, stream_options={"include_usage": True}, messages=[{"role": "user", "content": text}], thread_id=tid, session_id=tid, context_overflow="truncate_oldest", repetition_penalty=1, max_tokens=a.ctx, **({} if a.free else {"seed": seed}), permission_mode="off", bypass_permissions=False, sandbox_level="low", enable_tools=True, enabled_tools=["python", "terminal", "edit_file", "view_image", "view_file", "update_todos"], enable_thinking=think, mcp_enabled=False, mcp_server_ids=[], auto_heal_tool_calls=True, nudge_tool_calls=True, deduplicate_tool_calls=True, background_tool_calls=True, max_tool_calls_per_message=9999, tool_call_timeout=600, **SAMPLE)
    try:
        with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1", "x-unsloth-chat-model": "1"}, timeout=httpx.Timeout(limit, connect=20)) as r:
            if r.status_code != 200: return dict(error=f"{r.status_code} {r.read().decode()[:300]}")
            for line in r.iter_lines():
                if time.time() - t0 > limit: end = "time limit"; break
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                e = json.loads(line[6:])
                if e.get("error"): err = str(e["error"])[:300]
                if e.get("type") == "tool_start":
                    i = e["tool_call_id"]
                    if i not in calls: calls[i] = dict(name=e["tool_name"], args={}, result=None, at=round(time.time() - t0, 1)); order.append(i)
                    calls[i]["args"] = e.get("arguments") or calls[i]["args"]
                elif e.get("type") == "tool_end" and e["tool_call_id"] in calls: x = str(e.get("result") or ""); calls[e["tool_call_id"]].update(result=x[:700], size=len(x), last=x[-260:] if len(x) > 700 else "")
                for c in e.get("choices") or []: said += (c.get("delta") or {}).get("content") or ""; end = c.get("finish_reason") or end
    except httpx.HTTPError as e: err = repr(e)[:200]; end = end or "time limit"
    secs = round(time.time() - t0, 1)
    if end == "time limit": time.sleep(4)
    return dict(calls=[calls[i] for i in order], said=said[-1500:], error=err, end=end, secs=secs, told=[list(t) for t in told])
rows = []
for n in pick(a.tasks):
    if (time.time() - T0) / 60 > a.limit_min: print("BUDGET at", n, flush=True); break
    seed = seeds[0]; tid = f"S-{n}-{seed}"; code = n in fix_tasks.TASKS; wd = Path(T_._get_workdir(tid)); wd.mkdir(parents=True, exist_ok=True)
    if code: t = long_write.TASKS[n]; files, prompt = t["setup"], t["prompt"]
    else: files, prompt, want = docs_tasks.make(n, seed)
    for f, x in files.items(): (wd / f).write_text(x)
    g = ask(tid, prompt, seed, a.code_limit if code else a.doc_limit)
    if code: sc = long_write.score(n, str(wd)); g["right"], g["of"] = sc["right"], sc["of"]
    else: g["right"], g["of"], g["want"] = int(docs_tasks.right(want, g.get("said", ""))), 1, want
    c = g.get("calls") or []; tt = g.get("told") or []
    rows.append(dict(seen=list(SEEN), model=repo, ctx=a.ctx, arm=a.child, task=n, seed=seed, code=code, plain=n.startswith("p_"), tools=tools_seen[0] if tools_seen else [], wrote=int(sum(x[3] for x in tt)), read=int(sum(x[1] for x in tt)), model_s=round(sum(x[2] + x[4] for x in tt) / 1000, 1), n=len(c), **g))
    print("ROW", a.child, a.ctx, n, seed, "right", g["right"], "/", g["of"], "want", g.get("want"), "wrote", rows[-1]["wrote"], "calls", len(c), "secs", g.get("secs"), g.get("end"), g.get("error"), "first", (c[0]["name"], str(c[0]["args"])[:60], str(c[0]["result"])[:50]) if c else None, flush=True); a.out.write_text(json.dumps(rows))
b.unload_model(); os._exit(0)
