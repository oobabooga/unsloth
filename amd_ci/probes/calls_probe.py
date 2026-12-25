#!/usr/bin/env python3
"""Probe: a run of long file writes with auto-compaction off, on THIS checkout's own tool loop. Does the model still know what it wrote, and how much does llama-server read?"""
import argparse, json, os, re, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--ctx", type=int, default=8192); ap.add_argument("--files", type=int, default=10); ap.add_argument("--task", default="recipes"); ap.add_argument("--child", default=""); ap.add_argument("--limit-min", type=float, default=50)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); home = a.out.resolve().parent / f"callshome_{a.state}"; home.mkdir(parents=True, exist_ok=True); rows = []; logs = []
    env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin_llama_cpp(), UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); n = len(a.models.split(","))
    for i, m in enumerate(a.models.split(",")):
        f = a.out.resolve().parent / f"calls_{a.state}_{i}.json"; left = (a.limit_min - (time.time() - T0) / 60) / (n - i)
        p = subprocess.run([sys.executable, __file__, "--state", a.state, "--checkout", str(a.checkout), "--out", str(f), "--models", m, "--seeds", str(a.seeds), "--ctx", str(a.ctx), "--files", str(a.files), "--task", a.task, "--limit-min", str(left), "--child", "1"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(x[:900] for x in p.stdout.splitlines() if x.startswith(("LOADED", "SAMPLING", "TREE", "BUDGET", "ROW")) or "Error" in x or "Compacted" in x)[-60000:], flush=True)
        if p.returncode: print(p.stdout[-2500:])
        logs.append(f"{m} rc {p.returncode}"); rows += json.loads(f.read_text()) if f.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows), indent=1)); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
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
SAMPLE = page_sampling(repo)
told, chunks = [], b._iter_text_cancellable
def heard(*x, **k):
    tail, found = "", None
    try:
        for text in chunks(*x, **k):
            tail = (tail + (text if isinstance(text, str) else text.decode("utf-8", "replace")))[-6000:]; m = [re.findall(rf'"{n}":\s*([\d.]+)', tail) for n in ("cache_n", "prompt_n", "prompt_ms", "predicted_n")]
            if m[1]: found = [float((v or ["0"])[-1]) for v in m]
            yield text
    finally:
        if found: told.append(found)
b._iter_text_cancellable = heard
import logging; shorter = [0]; real_info = L_.logger.info
def info(text, *x, **k):
    if str(text).startswith("Compacted") and "completed tool call" in str(text): shorter[0] += 1
    return real_info(text, *x, **k)
L_.logger.info = info
TOOLS = [t for t in T_.ALL_TOOLS if t["function"]["name"] in ("terminal", "edit_file")]
ASK = f"Write {a.files} recipe files, bread1.md to bread{a.files}.md, with edit_file, one file per call. Invent a different bread for each. Line 1 of a file is 'Name: ' and the name of the bread, line 2 is 'Oven: ' and the temperature in degrees, any number from 100 to 300 that no other file has. After that write a full recipe of about 250 words. When all {a.files} files are written, answer with a list of every file, the name of its bread and its oven temperature."
EDITS = [1, 2, a.files // 2, a.files - 2, a.files]
if a.task == "code": ASK = f"Work through this list with edit_file, one file per call. Part A: write {a.files} Python files, part1.py to part{a.files}.py. In each, line 1 is LIMIT = a number of your choice between 100 and 900 that no other file has, then a function named after what it does (a different one in each file) of about 40 lines that uses LIMIT, with a short comment on every step. Part B, only after all {a.files} files are written: in " + ", ".join(f"part{k}.py" for k in EDITS) + f" raise LIMIT by exactly 1 and change nothing else in the file. Part C: answer with a list of all {a.files} files, one line each: the file, its LIMIT now, the name of its function."
flat = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()
for seed in range(1, a.seeds + 1):
    if time.time() - T0 > a.limit_min * 60: print("BUDGET at seed", seed); break
    sid = f"calls-{a.state}-{seed}"; told.clear(); shorter[0] = 0; extra, log_, calls, answer, err = {}, [], [], "", ""; stop = threading.Event(); timer = threading.Timer(900, stop.set); timer.start(); t0 = time.time()
    try:
        for e in b.generate_chat_completion_with_tools(messages=[{"role": "user", "content": ASK}], tools=TOOLS, session_id=sid, **SAMPLE, seed=seed, context_overflow=None, max_tool_iterations=60, permission_mode="off", bypass_permissions=True, enable_thinking=False, cancel_event=stop):
            if e.get("type") == "content": answer = e.get("text") or ""
            elif e.get("type") == "tool_start" and e.get("arguments"): log_.append((e["tool_name"], 0, 0, e["arguments"])) or calls.append([e["tool_name"], len(json.dumps(e["arguments"])), str(e["arguments"].get("path") or e["arguments"].get("command"))[:80]])
    except Exception as x: err = repr(x)[:300]
    timer.cancel(); right = wrote = 0; miss = []; where = Path(T_._get_workdir(sid)); said = [flat(x) for x in answer.splitlines()]
    if a.task == "code":
        first, edited, intact, runs = {}, 0, 0, 0
        for name, _, where_, args in log_: 
            m = re.search(r"part(\d+)\.py", str(args.get("path"))); text = str(args.get("edits") or args)
            if m and int(m[1]) not in first and re.search(r"LIMIT\s*=\s*(\d+)", text): first[int(m[1])] = (int(re.search(r"LIMIT\s*=\s*(\d+)", text)[1]), len(text))
        for k in range(1, a.files + 1):
            f = where / f"part{k}.py"; text = f.read_text(errors="replace") if f.exists() else ""; limit = re.search(r"^LIMIT\s*=\s*(\d+)", text, re.M); fun = re.search(r"^def (\w+)", text, re.M)
            if not (limit and fun): continue
            wrote += 1
            try: compile(text, "x", "exec"); runs += 1
            except (SyntaxError, ValueError): pass
            if k in EDITS and k in first: edited += int(limit[1]) == first[k][0] + 1; intact += len(text) > first[k][1] * 0.7
            good = any(re.search(rf"part{k}\b", x) and limit[1] in x and fun[1] in x for x in answer.splitlines()); right += good
            if not good: miss.append(k)
        extra = dict(edited=edited, intact=intact, edits_of=len(EDITS), runs_ok=runs)
    for k in range(1, a.files + 1) if a.task != "code" else ():
        f = where / f"bread{k}.md"; text = f.read_text(errors="replace") if f.exists() else ""; name = re.search(r"Name:\**\s*(.+)", text); oven = re.search(r"Oven:\D*(\d{3})", text)
        if not (name and oven): continue
        wrote += 1; good = any(flat(name[1]) in x and oven[1] in x for x in said) or (flat(name[1]) in flat(answer) and oven[1] in answer); right += good
        if not good: miss.append(k)
    rows.append(dict(**extra, model=repo, seed=seed, wrote=wrote, right=right, miss=miss, calls=len(calls), long=sum(c[1] > 800 for c in calls), looked=sum(c[0] == "terminal" or c[1] < 200 for c in calls), rounds=len(told), read=sum(t[1] for t in told), cached=sum(t[0] for t in told), read_s=round(sum(t[2] for t in told) / 1000, 1), secs=round(time.time() - t0, 1), stopped=stop.is_set(), shortened=shorter[0], error=err, answer=answer[-900:], reads=[t[1] for t in told])); print("ROW", json.dumps(rows[-1])[:800], flush=True); a.out.write_text(json.dumps(rows))
b.unload_model(); os._exit(0)
