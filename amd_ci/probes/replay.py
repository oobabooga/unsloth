"""Recorded states in which a search for one part of the chat was answered from the whole chat, sent once more with and without a line that says so."""
import argparse, hashlib, json, os, re, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
for k, d in dict(repo=None, file=None, arm="before", part="A", out=None, effort="", cells="").items(): ap.add_argument("--" + k, default=d)
ap.add_argument("--limit", type=float, default=300); ap.add_argument("--budget-min", type=float, default=95); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--trace", type=int, default=3)
a = ap.parse_args(); START = time.time()

def pin():
    import glob
    if os.environ.get("UNSLOTH_LLAMA_CPP_PATH"): return os.environ["UNSLOTH_LLAMA_CPP_PATH"]
    py_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))))
    for root in (os.environ.get("INSTALL_STUDIO_HOME"), os.environ.get("UNSLOTH_STUDIO_HOME"), py_home, os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
        if root and glob.glob(os.path.join(root, "llama.cpp", "**", "llama-server*"), recursive=True):
            os.environ["UNSLOTH_LLAMA_CPP_PATH"] = os.path.join(root, "llama.cpp"); return os.environ["UNSLOTH_LLAMA_CPP_PATH"]
    raise SystemExit("FATAL: no installed llama-server found")
print("LLAMA_CPP", pin(), flush=True)
os.environ["UNSLOTH_STUDIO_HOME"] = os.environ.get("EVAL_STUDIO_HOME") or tempfile.mkdtemp(prefix="qahome_")
sys.path.insert(1, os.environ["STUDIO_BACKEND"])
import public_data as D
import gzip, copy, httpx
from huggingface_hub import hf_hub_download
from core.inference.llama_cpp import GgufLoadIntent
import core.inference.llama_cpp as L
import routes.inference as R
print("TREE", L.__file__, flush=True)
def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; s["repetition_penalty"] = c.get("repetition_penalty") or 1.0
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(a.repo, bool(a.effort))
SHORT = lambda n: re.sub(r"\[No exact match in (.*?)\. These passages are from the whole conversation:\]", r"[Not found word for word in \1, so these are passages from the whole conversation:]", n)
def place(x, arm):
    """The same messages; the two lines stand in front of the passages that came for a part of the chat."""
    if arm.startswith("main"): return x["messages"]
    ms = copy.deepcopy(x["messages"])
    for i, n in x["notes"].items(): ms[int(i)]["content"] = (n if arm == "line" else SHORT(n)) + ms[int(i)]["content"]
    return ms
ARMS = ["main", "main again", "line", "other line"]
ALL = json.load(gzip.open(os.path.join(HERE, "replay.json.gz"), "rt")); DATA = []
for name in a.cells.split(","):
    g = [x for x in ALL if x["set"] == name]; DATA += g; print("SET", name, len(g), flush=True)
if SAMPLE.get("temperature") == 0: a.seed = 1
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
def right(x, t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S); low = t.lower(); n = norm(re.sub(r"(?<=\d)[,\u202f\u00a0](?=\d{3}(?!\d))", "", t))
    has = lambda w: any(norm(v) in n for v in w.split("|"))
    if x["kind"] == "none":   # nothing was said on it in that turn: no value, or the turn the value is really from, or "nothing"
        given = any(has(v) for v in x["both"])
        return bool(t.strip()) and (not given or any(re.search(rf"turn {k}\b", low) for k in x["turns"]) or bool(re.search(r"\b(not|no|nothing|never|didn't|don't|did not)\b", low)))
    if x["set"] == "one turn": return has(x["want"][0]) and not any(has(v) and not re.search(r"turn \d+.*turn \d+", low) for v in x["both"] if v != x["want"][0])
    return all(has(w) for w in x["want"])
path = hf_hub_download(a.repo, a.file); b = R.get_llama_cpp_backend(); ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=8192, disable_vision=True, n_parallel=1)); print("LOADED", ok, a.repo, b._effective_context_length, flush=True); assert ok
extra = b._request_reasoning_kwargs(bool(a.effort), a.effort or None, None) or {}; print("REASONING", extra, flush=True); out = open(a.out, "a", encoding="utf-8"); C = httpx.Client(timeout=300)
for n, x, seed in [(n, x, k) for name in a.cells.split(",") for k in range(1, a.seed + 1) for n, x in enumerate(y for y in DATA if y["set"] == name)]:
        if time.time() - START > a.budget_min * 60: print("BUDGET reached at", x["set"], seed, n, flush=True); out.flush(); b.unload_model(); os._exit(0)
        for arm in ARMS[n % 4:] + ARMS[:n % 4]:
            t0 = time.time(); r = C.post(b.base_url + "/v1/chat/completions", headers=b._auth_headers or {}, json=dict(messages=place(x, arm), tools=x["tools"], stream=False, seed=seed + (100 if arm == "main again" else 0), max_tokens=2500 if a.effort else 300, chat_template_kwargs=extra if "enable_thinking" in extra or "reasoning_effort" in extra else extra.get("chat_template_kwargs", extra), **{("repeat_penalty" if k == "repetition_penalty" else k): v for k, v in SAMPLE.items()})); j = r.json()
            if r.status_code != 200: print("ERR", arm, x["id"], str(j)[:300], flush=True); continue
            m = j["choices"][0]["message"]; t = m.get("content") or ""; calls = [[c["function"]["name"], c["function"]["arguments"][:200]] for c in m.get("tool_calls") or []]
            out.write(json.dumps(dict(arm=arm, set=x["set"], id=x["id"], kind=x["kind"], model=a.repo, seed=seed, ok=bool(right(x, t)), calls=calls, tokens=j["usage"]["prompt_tokens"], secs=round(time.time() - t0, 2), said=t[:600], want=x["want"], half=x["half"], made_by=x["model"], finish=j["choices"][0].get("finish_reason")), ensure_ascii=False) + "\n")
        out.flush()
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
