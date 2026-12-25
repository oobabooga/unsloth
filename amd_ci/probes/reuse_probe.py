#!/usr/bin/env python3
"""Probe: a new question after a tool run, with and without llama-server's --cache-reuse (text identical): tokens read, seconds to the first token, memory, right answers. Observes only."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True, help="repo:file:size:chats[:extra server flags with + for a space], ..."); ap.add_argument("--child", default=""); ap.add_argument("--limit-min", type=float, default=170)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); home = a.out.resolve().parent / f"reusehome_{a.state}"; home.mkdir(parents=True, exist_ok=True); rows = []; logs = []
    env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin_llama_cpp(), UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", LLAMA_ARG_LOG_VERBOSITY="4"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    for m in a.models.split(","):
        if time.time() - T0 > a.limit_min * 60: logs.append(f"BUDGET before {m}"); break
        f = a.out.resolve().parent / f"reuse_{a.state}_{len(logs)}.json"
        p = subprocess.run([sys.executable, __file__, "--state", a.state, "--checkout", str(a.checkout), "--out", str(f), "--models", m, "--child", "1"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        keep = [x for x in p.stdout.splitlines() if x.startswith(("ROW", "ARGV", "LOADED", "SAMPLING", "NOTE")) or "Traceback" in x or "Error" in x]; print("\n".join(x[:900] for x in keep), flush=True)
        if p.returncode: print(p.stdout[-2500:])
        logs.append(f"{m} rc {p.returncode}"); rows += json.loads(f.read_text()) if f.exists() else []
        a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows), indent=1))
    sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx
from huggingface_hub import hf_hub_download
from core.inference.llama_cpp import GgufLoadIntent
from utils.inference import load_inference_config
import routes.inference as R
repo, file, size, chats, *extra = a.models.split(":"); size, chats = int(size), int(chats); extra = [x for x in (extra[0].split("+") if extra else []) if x]; path = hf_hub_download(repo, file); rows = []
c = load_inference_config(repo); SAMPLE = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; print("SAMPLING", repo, SAMPLE)
oss = "gpt-oss" in repo.lower(); b = R.get_llama_cpp_backend()
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=size + 4096, disable_vision=True, n_parallel=1, extra_args=tuple(extra) or None)); pid = getattr(b._process, "pid", 0)
argv = [x.decode() for x in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if x]; print("LOADED", ok, repo, size, b._effective_context_length); print("ARGV", " ".join(argv[1:])); assert ok
def log_text(): return b._llama_log_path.read_text(errors="replace") if b._llama_log_path and b._llama_log_path.exists() else ""
KEYS = re.compile(r"restored context checkpoint.*|forcing full prompt.*|reusing chunk with size \d+|cache.reuse is not.*")
def memory():
    rss = int(re.search(r"VmRSS:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())[1]) // 1024; g = {}
    for d in Path("/sys/class/drm").glob("card*/device/mem_info_*_used"): g[d.name] = int(d.read_text()) >> 20
    fd = {}
    for f in Path(f"/proc/{pid}/fdinfo").glob("*"):
        try:
            for k, v in re.findall(r"drm-memory-(\w+):\s+(\d+) KiB", f.read_text()): fd[k] = max(fd.get(k, 0), int(v) // 1024)
        except OSError: pass
    return dict(rss=rss, card=g, own=fd)
C = httpx.Client(timeout=900, headers=getattr(b, "_auth_headers", None) or {})
TOOL = [{"type": "function", "function": {"name": "read_log", "description": "Read one numbered log file.", "parameters": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]}}}]
KW = lambda think: {"reasoning_effort": "low"} if oss else {"enable_thinking": think}
def send(ms, n, seed, think=False):
    """Streamed, so that the time to the first token is what a reader waits for."""
    before = len(log_text()); t = time.time(); first = None; text = ""; tm = {}
    with C.stream("POST", b.base_url + "/v1/chat/completions", json=dict(messages=ms, tools=TOOL, max_tokens=n, cache_prompt=True, stream=True, seed=seed, chat_template_kwargs=KW(think), **SAMPLE)) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: {"): continue
            d = json.loads(line[6:]); x = (d.get("choices") or [{}])[0].get("delta") or {}
            if first is None and (x.get("content") or x.get("reasoning_content") or x.get("tool_calls")): first = time.time() - t
            text += x.get("content") or ""; tm = d.get("timings") or tm
    time.sleep(0.2); notes = [m[0] for m in KEYS.finditer(log_text()[before:])]
    return text, dict(cache_n=tm.get("cache_n"), prompt_n=tm.get("prompt_n"), prompt_ms=round(tm.get("prompt_ms") or 0), first=round(first or 0, 3), chunks=sum(x.startswith("reusing") for x in notes), notes=[x[:110] for x in notes if not x.startswith("reusing")][-3:])
def count(ms): p = C.post(b.base_url + "/apply-template", json=dict(messages=ms, tools=TOOL, chat_template_kwargs=KW(True))).json()["prompt"]; return len(C.post(b.base_url + "/tokenize", json=dict(content=p)).json()["tokens"])
code = lambda k, s: f"Q{(k * 7919 + s * 131 + 1234) % 9000 + 1000}"
lines = 12 if size <= 16384 else 32
def log(k, s): return "\n".join([f"2026-12-20 04:{i // 60:02}:{i % 60:02} job-{k} worker finished step {i * 7 + k} without errors" for i in range(lines)] + [f"ALERT disk {code(k, s)} is failing"])
THOUGHT = "The user wants every log read. Log {p} was mostly routine, the worker finished its steps without errors, and there was one alert about a disk at the end that I should remember. I am not sure yet whether the alerts belong together, so I will not guess. The next one in order is log {k}, so I call read_log with the number {k} and look at its last line first."
def case(what, seed, ms, k, s, **x):
    t, r = send(ms, 400 if oss else 40, seed); right = code(k, s) in t
    rows.append(dict(model=repo, extra=extra, size=size, what=what, seed=seed, asked=k, right=right, answer=t[-80:], **r, **x)); print("ROW", json.dumps(rows[-1]), flush=True); a.out.write_text(json.dumps(rows)); return t.strip() or "I do not know."
for seed in range(1, chats + 1):
    ms = [{"role": "system", "content": f"You are assistant number {seed}. Read the logs with read_log, one number after the other, starting at 1."}, {"role": "user", "content": f"Read all the logs of job {seed}."}]; steps = []
    step = count(ms + [dict(role="user", content=log(1, seed) + THOUGHT)]) - count(ms) + 40
    while len(steps) * step < size * 0.88 - 300:
        k = len(steps) + 1; ms.append(dict(role="assistant", content="", reasoning_content=THOUGHT.format(p=k - 1, k=k), tool_calls=[dict(id=f"call{k:05}", type="function", function=dict(name="read_log", arguments=json.dumps({"number": k})))])); steps.append(len(ms)); ms.append(dict(role="tool", name="read_log", tool_call_id=f"call{k:05}", content=log(k, seed)))
    N = len(steps); _, r = send(ms, 1, seed, think=True); rows.append(dict(model=repo, extra=extra, size=size, what="run", seed=seed, steps=N, **r))
    ms.append(dict(role="assistant", content=f"I have read all {N} logs.")); ask = lambda k: dict(role="user", content=f"Which disk does log {k} report as failing? Answer with the disk only.")
    for i, k in enumerate([N // 2, 1, N, N // 3, 2 * N // 3, N - 2]):
        ms.append(ask(k)); ms.append(dict(role="assistant", content=case("question" if not i else "next questions", seed, ms, k, seed, memory=memory() if i == 5 else None)))
    half = N // 2; cut = [m if i not in steps[:half] else {**m, "content": "[Removed to save room]"} for i, m in enumerate(ms)]
    for i, k in enumerate([half + 2, N - 1, 3 * N // 4]):
        cut.append(ask(k)); cut.append(dict(role="assistant", content=case("cut" if not i else "after the cut", seed, cut, k, seed)))
print("NOTE", [x for x in KEYS.findall(log_text()) if "not" in x][:3]); b.unload_model(); os._exit(0)
