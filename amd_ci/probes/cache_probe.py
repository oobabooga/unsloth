#!/usr/bin/env python3
"""Probe: what llama-server keeps of a long chat when the next prompt changes near its end or far back. Studio's own load (its flags), real weights, real replies. Observes only."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True, help="repo:file[:extra server flags with + for a space], ..."); ap.add_argument("--sizes", default="8192,32768"); ap.add_argument("--child", default=""); ap.add_argument("--limit-min", type=float, default=100); ap.add_argument("--slots", type=int, default=0)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); home = a.out.resolve().parent / f"cachehome_{a.state}"; home.mkdir(parents=True, exist_ok=True); rows = []; logs = []
    env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin_llama_cpp(), UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", LLAMA_ARG_LOG_VERBOSITY="4"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    for m in a.models.split(","):
        if time.time() - T0 > a.limit_min * 60: logs.append(f"BUDGET before {m}"); break
        f = a.out.resolve().parent / f"cache_{a.state}_{len(logs)}.json"
        p = subprocess.run([sys.executable, __file__, "--state", a.state, "--checkout", str(a.checkout), "--out", str(f), "--models", m, "--sizes", a.sizes, "--slots", str(a.slots), "--child", "1"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        keep = [x for x in p.stdout.splitlines() if x.startswith(("ROW", "ARGV", "LOADED", "FATAL", "GREW")) or "Traceback" in x or "Error" in x]; print("\n".join(x[:900] for x in keep), flush=True)
        if p.returncode: print(p.stdout[-2500:])
        logs.append(f"{m} rc {p.returncode}"); rows += json.loads(f.read_text()) if f.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows), indent=1)); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx
from huggingface_hub import hf_hub_download
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
repo, file, *extra = a.models.split(":"); extra = [x for x in (extra[0].split("+") if extra else []) if x]; path = hf_hub_download(repo, file); rows = []
b = R.get_llama_cpp_backend(); slots = a.slots or 1
def log_text(): return b._llama_log_path.read_text(errors="replace") if b._llama_log_path and b._llama_log_path.exists() else ""
KEYS = re.compile(r"restored context checkpoint.*|forcing full prompt.*|created context checkpoint \d+ of \d+ .*|erasing.*checkpoint.*|erased invalidated.*|found better prompt.*|selected slot by.*|cache reuse is not.*|prompt cache update took.*")
TOOL = [{"type": "function", "function": {"name": "read_log", "description": "Read one numbered log file.", "parameters": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]}}}]
def log(k, salt, n, word="without errors"): return "\n".join(f"2026-12-20 04:{i // 60:02}:{i % 60:02} job-{salt}-{k} worker finished step {i * 7 + k} {word}" for i in range(n))
for size in map(int, a.sizes.split(",")):
    ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=size + 4096, disable_vision=True, n_parallel=slots, extra_args=tuple(extra) or None)); pid = getattr(b._process, "pid", 0)
    argv = [x.decode() for x in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if x]; print("LOADED", ok, repo, size, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None)); print("ARGV", " ".join(argv[1:])); assert ok
    C = httpx.Client(timeout=900, headers=getattr(b, "_auth_headers", None) or {})
    def send(ms, what, tools=TOOL, choice="auto", n=48, **row):
        before = len(log_text()); t = time.time()
        r = C.post(b.base_url + "/v1/chat/completions", json=dict(messages=ms, tools=tools, tool_choice=choice, temperature=0, max_tokens=n, cache_prompt=True, timings_per_token=False, chat_template_kwargs={"enable_thinking": False})); r.raise_for_status(); d = r.json(); tm = d["timings"]; time.sleep(0.3)
        notes = [m[0] for m in KEYS.finditer(log_text()[before:])]
        if what: rows.append(dict(model=repo, extra=extra, size=size, what=what, cache_n=tm.get("cache_n"), prompt_n=tm.get("prompt_n"), prompt_ms=round(tm.get("prompt_ms") or 0), secs=round(time.time() - t, 2), notes=[x[:200] for x in notes][-14:], **row)); print("ROW", json.dumps(rows[-1]), flush=True)
        return d["choices"][0]["message"]
    def count(ms, tools=TOOL): p = C.post(b.base_url + "/apply-template", json=dict(messages=ms, tools=tools, chat_template_kwargs={"enable_thinking": False})); assert p.status_code == 200, "TEMPLATE Error " + p.text[:400]; p = p.json()["prompt"]; return C.post(b.base_url + "/tokenize", json=dict(content=p, add_special=True)).json()["tokens"]
    def common(x, y): return next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    per = 600 if size <= 8192 else 1500
    def grow(salt):
        """A chat as a run makes it: each request adds the reply the model gave and one more result."""
        ms = [{"role": "system", "content": f"You are assistant number {salt}. Read the logs with read_log, one number after the other, starting at 1. Go on until you are told to stop."}, {"role": "user", "content": f"Read all the logs of job {salt}."}]; steps = []
        while True:
            last = count(ms)
            if len(last) > size - per - 200: break
            m = send(ms, None, choice="required"); calls = m.get("tool_calls") or []
            if not calls: calls = [dict(id=f"c{len(steps)}", type="function", function=dict(name="read_log", arguments=json.dumps({"number": len(steps) + 1})))]
            calls = calls[:1]
        try: assert isinstance(json.loads(calls[0]["function"]["arguments"]).get("number"), int)
        except Exception: calls[0]["function"]["arguments"] = json.dumps({"number": len(steps) + 1})   # cut or made up: the template must be able to read it
        ms.append({k: v for k, v in dict(role="assistant", content=m.get("content") or "", tool_calls=calls, reasoning_content=m.get("reasoning_content")).items() if v is not None}); steps.append(len(ms)); ms.append(dict(role="tool", name="read_log", tool_call_id=calls[0]["id"], content=log(len(steps), salt, per // 34))); assert len(count(ms)) > len(last), f"the prompt does not grow: {ms[-2:]}"
        return ms, steps
    def changed(ms, at): ms = [dict(m) for m in ms]; ms[at]["content"] = "[Removed to save room]"; return ms
    for salt, what in enumerate(("added at the end", "changed one step up", "changed three steps up", "changed near the start", "ten old results shortened", "a new question after the run"), 11 + size // 1000):
        ms, steps = grow(salt); base = count(ms); send(ms, f"{what}: the prompt before", choice="required", total=len(base), shared=None); print("GREW", len(steps), len(base))
        more = [dict(role="assistant", content="", tool_calls=[dict(id="x1", type="function", function=dict(name="read_log", arguments='{"number": 99}'))]), dict(role="tool", tool_call_id="x1", content=log(99, salt, 8))]
        new = {"added at the end": lambda: ms + more, "changed one step up": lambda: changed(ms, steps[-1]) + more, "changed three steps up": lambda: changed(ms, steps[-3]) + more, "changed near the start": lambda: changed(ms, steps[0]) + more,
               "ten old results shortened": lambda: [m if i not in steps[:10] else {**m, "content": "[Removed to save room]"} for i, m in enumerate(ms)] + more, "a new question after the run": lambda: ms + [dict(role="assistant", content="I read them."), dict(role="user", content="Which job was it?")]}[what]()
        n = count(new); send(new, what, total=len(n), shared=common(base, n)); send(ms, f"{what}: back to the first version", total=len(base), shared=common(base, n)); again = ms + more; send(again, f"{what}: and on from it", total=len(count(again)), shared=len(base))
    a.out.write_text(json.dumps(rows))
b.unload_model(); os._exit(0)
