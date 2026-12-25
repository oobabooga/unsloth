"""Diagnosis: like public_qa.py, for LongMemEval, and records the full prompts, what the chat archive holds and where the evidence turns rank. Runs the picked public questions against the real Studio server over HTTP (POST /v1/chat/completions, the fields the app sends). Only the network fetch of a page is replaced: the page text comes from the dataset."""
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
from core.inference.tools import recall_block
from core.rag.tool import CONVERSATION_RECALL_HEADER as RULES
print("TREE", L.__file__, flush=True)
def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; s["repetition_penalty"] = c.get("repetition_penalty") or 1.0
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(a.repo, bool(a.effort)); CUT = RULES.index("Where two turns"); INTRO, WINS = RULES[:CUT].strip(), RULES[CUT:]
def last_rule(t): return t.replace(RULES, INTRO, 1) + "\n\n" + WINS if RULES in t else t
def marked(t):
    """Every quote behind the first one says in words that it is later."""
    seen = []
    def one(m): seen.append(m[1]); return m[0] + (f"(turn {m[1]}, said later than turn {seen[-2]})\n" if len(seen) > 1 else f"(turn {m[1]}, the earliest one here)\n")
    return re.sub(r'<chunk id="\d+"[^>\n]*? turn="(\d+)"[^>\n]*>\n', one, t)
def place(x, arm):
    """The same passages and question, each arm one change. main: a call behind the question, as recorded; the passages are listed oldest first in all arms."""
    ms = x["messages"]
    if arm == "main": return ms
    if arm == "main, more passages": return x.get("more")
    ms = copy.deepcopy(ms); q, text = ms[-3]["content"], ms[-1]["content"]; ask = "\n\nThe user's message, for which these turns were looked up: " + q; front = lambda t: ms[:-3] + [dict(ms[-3], content=t)]
    if arm == "B": return front(recall_block(text) + q)
    if arm == "B, rule last": return front(recall_block(last_rule(text)) + q)
    if arm == "B, later marks": return front(recall_block(marked(text)) + q)
    if arm == "B, block behind question": return front(q + "\n\n" + recall_block(text).replace("The user's message follows after this block.", "The user's message stands before this block.").rstrip())
    ms[-1]["content"] = {"main, B's wording": recall_block(text).replace(" The user's message follows after this block.", "").rstrip(), "main + question": text + ask, "main, rule last + question": last_rule(text) + ask}[arm]; return ms
ARMS = ["main", "main, B's wording", "B", "B, rule last", "B, later marks", "B, block behind question", "main + question", "main, rule last + question", "main, more passages"]
ALL = json.load(gzip.open(os.path.join(HERE, "replay.json.gz"), "rt")); DATA = []
for name in a.cells.split(","):   # a model without recordings of its own gets the ones of Qwen3.5-4B
    g = [x for x in ALL if x["set"] == name and x["model"] == a.repo] or [x for x in ALL if x["set"] == name and x["model"] == "unsloth/Qwen3.5-4B-GGUF"]; DATA += g; print("SET", name, len(g), g[0]["model"], flush=True)
if SAMPLE.get("temperature") == 0: a.seed = 1
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
def right(x, t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S)
    if x["set"] == "chats": n = norm(re.sub(r"(?<=\d)[,\u202f\u00a0](?=\d{3}(?!\d))", "", t)); return all(any(norm(v) in n for v in w.split("|")) for w in x["want"])
    if x["set"] == "facts": return any(k in t.lower() for k in x["gold"].split("|"))
    return bool(D.score("longmemeval", dict(gold=x["gold"]), t)["ok"])
path = hf_hub_download(a.repo, a.file); b = R.get_llama_cpp_backend(); ok = b.load_model(GgufLoadIntent(model_identifier=a.repo, gguf_path=path, n_ctx=8192, disable_vision=True, n_parallel=1)); print("LOADED", ok, a.repo, b._effective_context_length, flush=True); assert ok
extra = b._request_reasoning_kwargs(bool(a.effort), a.effort or None, None) or {}; print("REASONING", extra, flush=True); out = open(a.out, "a", encoding="utf-8"); C = httpx.Client(timeout=300)
for n, x, seed in [(n, x, k) for name in a.cells.split(",") for k in range(1, (a.seed if name == "chats" else 1) + 1) for n, x in enumerate(y for y in DATA if y["set"] == name)]:
        if time.time() - START > a.budget_min * 60: print("BUDGET reached at", x["set"], seed, n, flush=True); out.flush(); b.unload_model(); os._exit(0)
        for arm in ARMS[n % 9:] + ARMS[:n % 9]:
            if arm == "main, more passages" and not x.get("more"): continue
            t0 = time.time(); r = C.post(b.base_url + "/v1/chat/completions", headers=b._auth_headers or {}, json=dict(messages=place(x, arm), tools=x["tools"], stream=False, seed=seed, max_tokens=700 if a.effort else 300, chat_template_kwargs=extra if "enable_thinking" in extra or "reasoning_effort" in extra else extra.get("chat_template_kwargs", extra), **{("repeat_penalty" if k == "repetition_penalty" else k): v for k, v in SAMPLE.items()})); j = r.json()
            if r.status_code != 200: print("ERR", arm, x["id"], str(j)[:300], flush=True); continue
            m = j["choices"][0]["message"]; t = m.get("content") or ""; calls = [[c["function"]["name"], c["function"]["arguments"][:200]] for c in m.get("tool_calls") or []]
            out.write(json.dumps(dict(arm=arm, set=x["set"], id=x["id"], kind=x["kind"], model=a.repo, seed=seed, ok=bool(right(x, t)), calls=calls, tokens=j["usage"]["prompt_tokens"], secs=round(time.time() - t0, 2), said=t[-400:], gold=x["gold"] or x["want"]), ensure_ascii=False) + "\n")
        out.flush()
print("FINISHED", flush=True); b.unload_model(); os._exit(0)
