#!/usr/bin/env python3
"""Probe: recorded prompts after a compaction, asked again as they were and with one line on the file that the request wrote. Records the next call."""
import argparse, json, os, random, re, subprocess, sys, time, urllib.request
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--part", type=int, default=1); ap.add_argument("--inner", default="")
a = ap.parse_args(); HERE = Path(__file__).resolve().parent
if a.state == "head": a.out.write_text(json.dumps({"state": "head", "skipped": True, "rows": []})); sys.exit(0)
if not a.inner:
    home = a.out.resolve().parent / "home"; home.mkdir(parents=True, exist_ok=True); env = dict(os.environ, UNSLOTH_STUDIO_HOME=str(home), RAG_EMBED_DEVICE="cpu", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    sys.exit(subprocess.run([sys.executable, str(HERE / "fileline_probe.py"), *sys.argv[1:], "--inner", "1"], env=env).returncode)
sys.path.insert(0, str(HERE)); from compact_model_eval import pin_llama_cpp
print("LLAMA_CPP", pin_llama_cpp(), flush=True); sys.path.insert(0, str(a.checkout.resolve() / "studio" / "backend"))
from huggingface_hub import hf_hub_download
from routes import inference as R
from core.inference.llama_cpp import GgufLoadIntent
from core.inference import tools as T, llama_cpp as L
print("TREE", L.__file__, flush=True); b = R.get_llama_cpp_backend()
FOUR = [T.WEB_SEARCH_TOOL, T.PYTHON_TOOL, T.TERMINAL_TOOL, T.EDIT_FILE_TOOL]
SETS = {"four": FOUR, "four and search_conversation": FOUR + [T.SEARCH_CONVERSATION_TOOL]}
def page_sampling(repo):
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "presence_penalty") if c.get(k) is not None}
    if "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
def ask(m, tools, seed, most=2000, had=()):
    """Streams the reply; ends it when a call holds four functions of the file, since its kind is clear then."""
    body = dict(messages=m, tools=tools, tool_choice="auto", **SAMPLE, seed=seed, max_tokens=most, stream=True, stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": True})
    req = urllib.request.Request(b.base_url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **({"Authorization": f"Bearer {b._api_key}"} if getattr(b, "_api_key", None) else {})})
    o = dict(think="", text="", calls=[], finish=None, prompt=None)
    with urllib.request.urlopen(req, timeout=400) as r:
        for line in r:
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data: {"): continue
            e = json.loads(line[6:])
            if e.get("usage"): o["prompt"] = e["usage"].get("prompt_tokens")
            for c in e.get("choices") or []:
                d = c.get("delta") or {}; o["think"] += d.get("reasoning_content") or ""; o["text"] += d.get("content") or ""; o["finish"] = c.get("finish_reason") or o["finish"]
                for t in d.get("tool_calls") or []:
                    while len(o["calls"]) <= t.get("index", 0): o["calls"].append(["", ""])
                    f = t.get("function") or {}; q = o["calls"][t.get("index", 0)]; q[0] += f.get("name") or ""; q[1] += f.get("arguments") or ""
            if o["calls"] and len({n for n in re.findall(r"def (\w+)\(", o["calls"][-1][1])} & set(had)) >= 4: o["finish"] = "stopped by the test"; break
    return o
rows = []; P = json.loads((HERE / "f1_points.json").read_text()); chosen = None
for repo, file in zip(a.repo.split(","), a.file.split(",")):
    path = hf_hub_download(repo, file)
    print("LOADED", repo, b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=8192, disable_vision=True, n_parallel=1)), flush=True)
    SAMPLE = page_sampling(repo)
    if chosen is None:
        for name, tools in SETS.items():
            d = [ask(p["arms"]["main"], tools, 1, most=1)["prompt"] - p["recorded_prompt"] for p in P[::24]]; print("PROMPT AGAINST RECORDED", name, d, flush=True)
            if not any(d): chosen = name
        if chosen is None: chosen = "four and search_conversation"; print("NO SET MEETS THE RECORDED COUNT", flush=True)
    t0 = time.time()
    for n, p in enumerate(P):
        arms = list(p["arms"].items()); random.shuffle(arms)
        for arm, m in arms:
            seed = random.SystemRandom().randrange(1, 2**31)
            try: o = ask(m, SETS[chosen], seed, had=p["had"]); err = ""
            except Exception as e: o, err = {}, repr(e)[:200]
            o["calls"] = [[c[0], c[1][:6000]] for c in o.get("calls", [])]
            rows.append(dict(model=repo, point=n, kind=p["kind"], where=p["where"], run=p["run"], arm=arm, seed=seed, part=a.part, tools=chosen, error=err, **o))
        if n % 12 == 0: print(n, repo[-20:], round(time.time() - t0), "s", flush=True); a.out.write_text(json.dumps({"state": a.state, "rows": rows}, ensure_ascii=False), encoding="utf-8")
    a.out.write_text(json.dumps({"state": a.state, "rows": rows}, ensure_ascii=False), encoding="utf-8")
b.unload_model(); os._exit(0)
