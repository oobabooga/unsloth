#!/usr/bin/env python3
"""Probe: the next step of a model at recorded points of a chat, with several forms of the same earlier messages. Studio builds the system prompt, tools and sampling; no tool runs."""
import argparse, copy, gzip, json, os, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--base-models", default="", help="repo:file@think@samples@sets, joined by ,"); ap.add_argument("--head-models", default=""); ap.add_argument("--models", default=""); ap.add_argument("--limit-min", type=float, default=100); ap.add_argument("--child", default="")
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); pin = pin_llama_cpp(); out = a.out.resolve().parent; rows, logs = [], []
    models = [m for m in getattr(a, a.state + "_models").split(",") if m]
    for i, m in enumerate(models):
        home = out / f"formshome_{a.state}_{i}"; home.mkdir(parents=True, exist_ok=True); f = out / f"forms_{a.state}_{i}.json"
        env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        left = (a.limit_min - (time.time() - T0) / 60) / (len(models) - i)
        p = subprocess.run([sys.executable, __file__, "--child", "1", "--state", a.state, "--checkout", str(a.checkout.resolve()), "--out", str(f), "--models", m, "--limit-min", str(left)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(x[:400] for x in p.stdout.splitlines() if x.startswith(("LOADED", "BUDGET", "ROW", "ERR", "BODY", "DONE")))[-60000:], flush=True)
        if p.returncode: print(p.stdout[-3000:])
        logs.append(f"{m} rc {p.returncode}"); rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows))); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx
from huggingface_hub import hf_hub_download
from core.inference import llama_cpp as L_, context_window as W_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
from compact_model_eval import page_sampling
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
name, think, samples, sets = a.models.split("@"); think = think == "1"; samples = int(samples); repo, file = name.split(":"); repo = "unsloth/" + repo; path = hf_hub_download(repo, file); b = R.get_llama_cpp_backend()
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=32768, disable_vision=True, n_parallel=1)); assert ok
print("LOADED", repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), "think", think, flush=True)
style, effort = b.reasoning_style, getattr(b, "_reasoning_effort_default", None) or "medium"; THINK = {}
if think:
    THINK = {"reasoning_effort": effort} if style == "reasoning_effort" else {"enable_thinking": True, "reasoning_effort": effort} if style == "enable_thinking_effort" else {"thinking": {"type": "enabled"}}
    if b.supports_preserve_thinking: THINK["preserve_thinking"] = bool(b.preserve_thinking_default)
elif b.supports_reasoning: THINK = {"enable_thinking": False}
GOT = {}
class Stop(Exception): pass
def grab(client, url, payload, *x, **k): GOT.update(url=url, body=copy.deepcopy(payload), headers=k.get("headers") or (x[1] if len(x) > 1 else None)); raise Stop("captured")
real = b._stream_with_retry; b._stream_with_retry = grab
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False; C = TestClient(app, raise_server_exceptions=False)
TOOLS = ["python", "terminal", "edit_file", "view_image", "update_todos"]; BODY = {}
for web in (False, True):
    GOT.clear(); t = f"forms-{web}"; tools = ["web_search"] * web + TOOLS
    with C.stream("POST", "/v1/chat/completions", json=dict(model=repo, stream=True, messages=[{"role": "user", "content": "Hello"}], thread_id=t, session_id=t, permission_mode="off", bypass_permissions=False, sandbox_level="high", background_tool_calls=True, auto_heal_tool_calls=True, nudge_tool_calls=True, tool_call_timeout=600, max_tokens=b._effective_context_length, context_overflow="truncate_oldest", enable_tools=True, enabled_tools=tools, **THINK, **page_sampling(repo, think)), headers={"X-Unsloth-Events": "1", "x-unsloth-timezone": "UTC"}) as r: text = "".join(r.iter_lines())
    assert GOT.get("body"), text[:500]; BODY[web] = copy.deepcopy(GOT); print("BODY", web, json.dumps(GOT["body"], default=str)[:300], flush=True)
SYSTEM = {w: [m for m in x["body"]["messages"] if m["role"] == "system"][:1] for w, x in BODY.items()}
Q = httpx.Client(timeout=1200)
def clean(ms):
    out = []
    for m in ms:
        m = {k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id", "name", "reasoning_content")}
        if m.get("content") is None: m["content"] = ""
        if not think: m.pop("reasoning_content", None)
        out.append(m)
    return out
def with_args(ms, ids, change):
    out = []
    for m in ms:
        if m.get("tool_calls"): m = {**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": change(c["function"]["name"], c["function"]["arguments"])}} if c["id"] in ids else c for c in m["tool_calls"]]}
        out.append(m)
    return out
PATHS = {"path", "file_path", "filePath"}
def leaves(args, floor, new):
    try: d = json.loads(args)
    except ValueError: return args
    def go(v, k=""):
        if isinstance(v, str): return new(v) if k not in PATHS and len(v) >= floor else v
        return {x: go(y, x) for x, y in v.items()} if isinstance(v, dict) else [go(x, k) for x in v] if isinstance(v, list) else v
    return json.dumps(go(d), ensure_ascii=False)
def begin(v, end):
    first = v.strip().split("\n")[0]; first = first if len(first) <= 80 else first[:80].rsplit(" ", 1)[0]; return f"{first} [... {len(v)} characters in all, {end}]"
def named(args, floor, end):
    try: d = json.loads(args)
    except ValueError: return args
    big = {k: v for k, v in d.items() if k not in PATHS and sum(map(len, re.findall(r".+", v if isinstance(v, str) else json.dumps(v)))) >= floor}
    return json.dumps({**{k: v for k, v in d.items() if k not in big}, **{f"{k}_omitted": f"{len(v if isinstance(v, str) else json.dumps(v))} characters, {end}" for k, v in big.items()}}, ensure_ascii=False) if big else args
def forms(kind, s):
    ms = clean(s["messages"])
    if kind == "sed":
        z = re.search(r"continue with:\n  (.*?)\)", ms[-1]["content"], re.S)[1]; whole = ms[-1]["content"]; ms[-1]["content"] = whole.replace(z, s["new"])
        only = clean(s["messages"]); only[-1]["content"], n = re.subn(r"( chars total)\. (?:Full|full|The first).*? -- continue with:\n  .*?\)", lambda m: f"{m[1]} -- continue with:\n  {s['new']})", whole, flags=re.S); assert n == 1 and ".unsloth_tool_output" not in only[-1]["content"][-300:], only[-1]["content"][-500:]
        return {"today": clean(s["messages"]), "only": only}
    last = max(i for i, m in enumerate(ms) if m["role"] == "user"); answers = {m["tool_call_id"]: str(m["content"]) for m in ms[last:] if m["role"] == "tool"}; calls = [c for m in ms[last:] for c in m.get("tool_calls") or []]
    if kind == "declined":
        ids = {c["id"] for c in calls if "declined to run" in answers.get(c["id"], "")[:80]}; now = ms
        for i in ids: now = W_.compact_refused_tool_arguments(now, i)
        return {"today": now, "whole": ms, "begin": with_args(ms, ids, lambda n, x: leaves(x, 110, lambda v: begin(v, "not run"))), "named": with_args(ms, ids, lambda n, x: named(x, 110, "not run"))}
    ids = {c["id"] for c in calls if "declined to run" not in answers.get(c["id"], "")[:80] and len(c["function"]["arguments"]) >= 1024}; now = ms
    for i in ids: now = W_.compact_executed_call_arguments(now, i)
    return {"today": now, "begin": with_args(ms, ids, lambda n, x: leaves(x, 256, lambda v: begin(v, "shortened to save room; the call ran"))), "named": with_args(ms, ids, lambda n, x: named(x, 256, "left out to save room; the call ran"))}
DATA = json.loads(gzip.decompress((HERE / "forms_states.json.gz").read_bytes())); out = open(a.out, "a", encoding="utf-8"); n = 0
work = [(kind, s) for part in sets.split("+") for kind, count in [part.split("=")] for s in DATA[kind][:int(count)]]
for k in range(1, samples + 1):
    for kind, s in work:
        F = forms(kind, s); web = bool(s.get("web")); base = BODY[web]["body"]
        for form, ms in F.items():
            if time.time() - T0 > a.limit_min * 60: print("BUDGET at sample", k, kind, s["id"], flush=True); out.flush(); b.unload_model(); os._exit(0)
            body = {**base, "messages": ms if kind == "sed" else [*SYSTEM[web], *ms], "stream": False, "seed": 1000 * k + n % 997, "max_tokens": 3000}; body.pop("stream_options", None)
            if kind == "sed": body["tools"] = s["tools"]
            t = time.time()
            try: r = Q.post(BODY[web]["url"], json=body, headers=BODY[web]["headers"] or {}); d = r.json()
            except Exception as e: print("ERR", type(e).__name__, str(e)[:200], flush=True); continue
            if r.status_code != 200: print("ERR", kind, form, s["id"], r.status_code, str(d)[:200], flush=True); out.write(json.dumps(dict(model=repo, kind=kind, id=s["id"], form=form, k=k, err=str(d)[:200])) + "\n"); continue
            m = d["choices"][0]["message"]; u = d.get("usage") or {}
            row = dict(model=repo, kind=kind, id=s["id"], form=form, k=k, calls=[(c["function"]["name"], c["function"]["arguments"][:3000]) for c in m.get("tool_calls") or []], text=(m.get("content") or "")[:1500], think=len(m.get("reasoning_content") or ""), finish=d["choices"][0].get("finish_reason"), prompt=u.get("prompt_tokens"), wrote=u.get("completion_tokens"), secs=round(time.time() - t, 1))
            out.write(json.dumps(row, ensure_ascii=False) + "\n"); out.flush(); print("ROW", json.dumps({**row, "text": row["text"][:60], "calls": [(x, y[:90]) for x, y in row["calls"]]})[:390], flush=True)
        n += 1
print("DONE", len(work), "states", f"{time.time() - T0:.0f}s", flush=True); b.unload_model(); os._exit(0)
