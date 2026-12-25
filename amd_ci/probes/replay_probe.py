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
print("TREE", L.__file__, flush=True); b = R.get_llama_cpp_backend()
offered = [T.WEB_SEARCH_TOOL, T.PYTHON_TOOL, T.TERMINAL_TOOL, T.EDIT_FILE_TOOL]
OLD = re.compile(r"Error: '([^']+)' already exists\. An empty 'old_string' only creates a new file; to change this one, pass the exact text to replace\.")
NEW = "Error: '{0}' already exists, so nothing was written. An empty 'old_string' only creates a new file; to change this one, pass the exact text to replace. To read it, call "
SEARCH = re.compile(r"To read it, call python with \{\"code\": \"print\(open\('([^']+)'\)\.read\(\)\)\"\}\.")
NUDGE = re.compile(r"\s*The tool call encountered an issue\. Please try a different approach or rephrase your request\.")
TEXTS = {"today": None, "no nudge": "", "python": lambda f: NEW.format(f) + "python with " + json.dumps({"code": f"print(open('{f}').read())"}) + ".", "terminal": lambda f: NEW.format(f) + "terminal with " + json.dumps({"command": f"cat {f}"}) + "."}
def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on. min_p is left to the server."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "presence_penalty") if c.get(k) is not None}
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
rows = []
for repo, file in zip(a.repo.split(","), a.file.split(",")):
  try:
    path = hf_hub_download(repo, file)
    if "00001-of-00002" in file: hf_hub_download(repo, file.replace("00001-of", "00002-of"))
    print("LOADED", repo, b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=8192, disable_vision=True, n_parallel=1)), flush=True)
  except Exception as e: print("SKIPPED", repo, repr(e)[:400], flush=True); continue
  SAMPLE = page_sampling(repo, a.think == "on")
  jobs = [("search", n, c, arm, seed) for n, c in enumerate(json.loads((HERE / "f1_search.json").read_text())) for arm in ("python", "terminal") for seed in (1, 2)]
  if "gemma" in repo: jobs += [("refusal", n, c, arm, seed) for n, c in enumerate(json.loads((HERE / "f1_replay.json").read_text())) for arm in ("today", "terminal") for seed in range(3, 11)]
  for kind, n, c, arm, seed in jobs:
      m = copy.deepcopy(c["messages"])
      if kind == "search" and arm == "terminal":
          m[-1]["content"], k = SEARCH.subn(lambda f: "To read it, call terminal with " + json.dumps({"command": f"cat {f[1]}"}) + ".", m[-1]["content"]); assert k, n
      if kind == "refusal" and arm == "terminal": m[-1]["content"] = OLD.sub(lambda f: TEXTS["terminal"](f[1]), m[-1]["content"], count=1)
      body = dict(messages=m, tools=offered, tool_choice="auto", **SAMPLE, seed=seed, max_tokens=700, chat_template_kwargs={"enable_thinking": a.think == "on"})
      req = urllib.request.Request(b.base_url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": f"Bearer {b._api_key}"} if getattr(b, "_api_key", None) else {})})
      try: x = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]; r = x["message"]; calls = [(q["function"]["name"], q["function"]["arguments"][:300]) for q in r.get("tool_calls") or []]; err = ""
      except Exception as e: x, r, calls, err = {}, {}, [], repr(e)[:200]
      rows.append(dict(model=repo, kind=kind, case=n, file=c["file"], arm=arm, seed=seed, finish=x.get("finish_reason"), calls=calls, think=(r.get("reasoning_content") or "")[-300:], text=(r.get("content") or "")[:200], error=err, recorded=c["next"]))
      if len(rows) % 20 == 0: print(len(rows), repo[-20:], kind, flush=True)
      a.out.write_text(json.dumps({"state": a.state, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
b.unload_model(); os._exit(0)
