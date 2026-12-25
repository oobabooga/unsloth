#!/usr/bin/env python3
"""Probe: recorded prompts that end in the refusal "already exists", asked again with the text of today and with others. Counts the next call."""
import argparse, collections, copy, json, os, re, subprocess, sys, urllib.request
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--seeds", type=int, default=6); ap.add_argument("--think", default="on"); ap.add_argument("--inner", default="")
a = ap.parse_args(); HERE = Path(__file__).resolve().parent
if a.state == "head": a.out.write_text(json.dumps({"state": "head", "skipped": True, "rows": []})); sys.exit(0)
if not a.inner:
    home = a.out.resolve().parent / "home"; home.mkdir(parents=True, exist_ok=True); env = dict(os.environ, UNSLOTH_STUDIO_HOME=str(home), RAG_EMBED_DEVICE="cpu", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    sys.exit(subprocess.run([sys.executable, str(HERE / "replay_probe.py"), *sys.argv[1:], "--inner", "1"], env=env).returncode)
sys.path.insert(0, str(HERE)); from compact_model_eval import pin_llama_cpp
print("LLAMA_CPP", pin_llama_cpp(), flush=True); sys.path.insert(0, str(a.checkout.resolve() / "studio" / "backend"))
from huggingface_hub import hf_hub_download
from routes import inference as R
from core.inference.llama_cpp import GgufLoadIntent
from core.inference import tools as T, llama_cpp as L
print("TREE", L.__file__, flush=True); b = R.get_llama_cpp_backend(); path = hf_hub_download(a.repo, a.file)
print("LOADED", b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=8192, disable_vision=True, n_parallel=1)), flush=True)
offered = [T.WEB_SEARCH_TOOL, T.PYTHON_TOOL, T.TERMINAL_TOOL, T.EDIT_FILE_TOOL]
OLD = re.compile(r"Error: '([^']+)' already exists\. An empty 'old_string' only creates a new file; to change this one, pass the exact text to replace\.")
TEXTS = {"today": None,
 "nothing written": "Error: '{0}' already exists, so nothing was written. An empty 'old_string' only creates a new file; to change this one, pass the exact text to replace.",
 "says how to read": "Error: '{0}' already exists, so nothing was written. An empty 'old_string' only creates a new file; to change this one, read it with `cat {0}` in the terminal and pass the exact text to replace."}
def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on. min_p is left to the server."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "presence_penalty") if c.get(k) is not None}
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(a.repo, a.think == "on")
rows = []
for n, c in enumerate(json.loads((HERE / "f1_replay.json").read_text())):
    for arm, text in TEXTS.items():
        m = copy.deepcopy(c["messages"]); assert OLD.search(m[-1]["content"]), n
        if text: m[-1]["content"] = OLD.sub(lambda f: text.format(f[1]), m[-1]["content"], count=1)
        for seed in range(1, a.seeds + 1):
            body = dict(messages=m, tools=offered, tool_choice="auto", **SAMPLE, seed=seed, max_tokens=700, chat_template_kwargs={"enable_thinking": a.think == "on"})
            req = urllib.request.Request(b.base_url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": f"Bearer {b._api_key}"} if getattr(b, "_api_key", None) else {})})
            try: x = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]; r = x["message"]; calls = [(q["function"]["name"], q["function"]["arguments"][:300]) for q in r.get("tool_calls") or []]; err = ""
            except Exception as e: x, r, calls, err = {}, {}, [], repr(e)[:200]
            rows.append(dict(case=n, file=c["file"], arm=arm, seed=seed, finish=x.get("finish_reason"), calls=calls, think=(r.get("reasoning_content") or "")[-300:], text=(r.get("content") or "")[:200], error=err, recorded=c["next"]))
    print("CASE", n, {arm: [q["calls"][0][0] if q["calls"] else q["finish"] or q["error"] for q in rows if q["case"] == n and q["arm"] == arm] for arm in TEXTS}, flush=True)
    a.out.write_text(json.dumps({"state": a.state, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
b.unload_model(); os._exit(0)
