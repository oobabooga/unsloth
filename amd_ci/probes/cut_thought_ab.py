"""How should a thought the window cuts go on?  Raw llama-server, one shared uncut thought per problem.

Every arm sees the same first segment (a prefix of the uncut run), so arms differ only in what
happens at the cut.  A window of W tokens is emulated by never letting prompt + reply pass W.
"""
import argparse, concurrent.futures as cf, glob, json, os, re, subprocess, sys, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="unsloth/Qwen3.5-4B-GGUF"); ap.add_argument("--file", default="Qwen3.5-4B-UD-Q4_K_XL.gguf")
ap.add_argument("--model", default=""); ap.add_argument("--server", default="")
ap.add_argument("--problems", default="problems.json"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--n", type=int, default=48)
ap.add_argument("--windows", default="4096"); ap.add_argument("--total", type=int, default=24576)
ap.add_argument("--arms", default="close,note,notemany,notebig,resume,headtail,handoff")
ap.add_argument("--slots", type=int, default=8); ap.add_argument("--limit-min", type=float, default=150)
ap.add_argument("--out", default="out"); ap.add_argument("--ngl", default="99"); ap.add_argument("--full", default="")
ap.add_argument("--build", default="cuda12-portable"); ap.add_argument("--gpus", type=int, default=0); ap.add_argument("--threads", type=int, default=0)
a = ap.parse_args()
T0 = time.time(); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(f"[{time.time()-T0:7.0f}s]", *x, flush=True)
TAG = "b13171-mix-036ab38"
CONTINUE = ("The previous turn reached the context limit during reasoning. Continue the user's "
            "task from the progress above. Check existing results before repeating any work.")
HANDOFF = ("The context is almost full and this work moves to a new session. Write a handoff for it: what is "
           "established so far (exact values and formulas), what was tried and ruled out, and what is left to do. "
           "Do not solve the rest here.")

OWN = ("The context is almost full, so before I go on I write down where I am. What is established so far (exact values and "
       "formulas), what I tried and ruled out, and what is left to do:\n\n")

def server_path():
    if a.server: return a.server
    if not os.path.isdir("llama"):
        url = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-{a.build}.tar.gz"
        os.makedirs("llama"); subprocess.run(f"curl -fsSL --retry 4 '{url}' | tar xz -C llama", shell=True, check=True)
    p = glob.glob("llama/**/llama-server", recursive=True)[0]; os.chmod(p, 0o755); return p

def model_path():
    if a.model: return a.model
    from huggingface_hub import hf_hub_download
    return hf_hub_download(a.repo, a.file)

def gpus():
    if a.gpus: return a.gpus
    try: return max(1, len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()))
    except Exception: return 1

srv, model = server_path(), model_path(); log("server", srv, "model", model)
libs = sorted({os.path.dirname(p) for p in glob.glob(sys.prefix + "/lib/python3*/site-packages/nvidia/*/lib/*.so*")} | set(glob.glob("/usr/local/cuda*/lib64")) | {os.path.dirname(srv)})
env = dict(os.environ, LD_LIBRARY_PATH=":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")]))
procs, ports = [], []
for g in range(gpus()):
    port = 18080 + g; e = dict(env)
    if gpus() > 1: e["CUDA_VISIBLE_DEVICES"] = str(g)
    cmd = [srv, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * (a.total + 3072)),
           "-ngl", a.ngl, "--jinja", "--no-webui", "-fa", "on", "--no-warmup"] + (["-t", str(a.threads)] if a.threads else [])
    procs.append(subprocess.Popen(cmd, stdout=open(f"{a.out}/server{g}.log", "w"), stderr=subprocess.STDOUT, env=e)); ports.append(port)

def post(port, path, body, timeout=5400):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())

for i, port in enumerate(ports):
    for _ in range(300):
        if procs[i].poll() is not None: print(open(f"{a.out}/server{i}.log").read()[-3000:]); sys.exit("server died")
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
        except Exception: time.sleep(2)
log("servers up", ports)
P0 = ports[0]
tok = lambda s: post(P0, "/tokenize", {"content": s, "add_special": False, "parse_special": True})["tokens"]
detok = lambda t: post(P0, "/detokenize", {"tokens": t})["content"]
def render(msgs, think=True):
    return post(P0, "/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": think}, "add_generation_prompt": True})["prompt"]

# The model's own closing text, and its turn change, read from the template
probe = render([{"role": "user", "content": "x"}, {"role": "assistant", "reasoning_content": "@@R@@", "content": "@@A@@"}, ])
m = re.search(r"@@R@@(.*?)@@A@@", probe, re.S)
CLOSE_TXT = m.group(1) if m else "\n</think>\n\n"
CLOSE = tok(CLOSE_TXT); CORE = max((t for t in CLOSE), key=lambda t: len(detok([t]).strip()) if detok([t]).strip() else 0)
CORE = tok(CLOSE_TXT.strip())[0]
turn = render([{"role": "user", "content": "x"}, {"role": "assistant", "content": "@@A@@"}, {"role": "user", "content": "@@U@@"}], think=False).split("@@A@@", 1)[1]
OPEN_TAIL = render([{"role": "user", "content": "x"}])[-40:]
log("close", repr(CLOSE_TXT), CLOSE, "core", CORE, "| turn", repr(turn), "| generation prompt ends", repr(OPEN_TAIL))
NL2 = {t for s in ("\n\n", ".\n\n", ":\n\n", "\n") for t in tok(s)[-1:]}

stats = threading.local()
def gen(port, prompt, n, seed):
    if n <= 0: return [], False
    r = post(port, "/completion", {"prompt": prompt, "n_predict": n, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                                   "seed": seed, "return_tokens": True, "cache_prompt": True})
    stats.gen += len(r["tokens"]); stats.prompt += r.get("timings", {}).get("prompt_n", 0) or 0; stats.calls += 1
    return r["tokens"], r.get("stop_type") == "eos"

def tail_at_line(ids, k):
    ids = ids[-k:]
    for i, t in enumerate(ids[:200]):
        if t in NL2: return ids[i + 1:]
    return ids

def number(text):
    b = re.findall(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    s = b[-1] if b else (re.findall(r"-?\d[\d,]*", text) or [""])[-1]
    s = re.sub(r"\\[,!;: ]|\\text\s*\{[^}]*\}|[,$\s]|\^\\circ|\\circ|\\%", "", s)
    m = re.fullmatch(r"-?0*(\d+)(?:\.0+)?", s)
    return (("-" if s.startswith("-") else "") + m.group(1)) if m else s

def split(ids):
    return (ids[:ids.index(CORE)], ids[ids.index(CORE) + 1:]) if CORE in ids else (ids, None)

EARLY = ("handoff", "handtail", "thinkhand", "owntail")   # the thought stops 700 tokens early
HAND = (*EARLY, "ownlate")
def answer_room(room): return max(room // 4, min(room // 2, 1024))

def run_arm(port, arm, p, first, ended_first, W, seed):
    """Returns (answer text, facts). `first` is the uncut run, so its prefix is what this window would hold."""
    msgs = [{"role": "user", "content": p["q"] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]
    P = tok(render(msgs)); R = W - len(P); info = dict(cuts=0, forced=False, answer_cuts=0, notes=[])
    def closed_then_answer(prompt, live, room):
        info["forced"] = True
        ids, done = gen(port, prompt + live + CLOSE, room - len(CLOSE), seed)
        return ids, done
    if arm == "close":
        b = R - answer_room(R); seg = first[:b]
        if CORE in seg: seg, done = first[:R], len(first) <= R and ended_first
        else:
            info["cuts"] = 1; ans, done = closed_then_answer(P, seg, R - b); seg = seg + [CORE] + ans
        prompt, live = P, []
    else:
        cutat = R - 700 if arm in EARLY else R
        seg, done = first[:cutat], len(first) <= cutat and ended_first; prompt, live = P, []
    used = len(seg); head = first[:R]
    while True:
        thought, ans = split(live + seg)
        if ans is not None:
            if done or info["answer_cuts"] >= 3: return ans, info
            info["answer_cuts"] += 1
            keep = ans[-(W // 2):]; base = P + CLOSE + keep
            more, done = gen(port, base, W - len(base), seed); used += len(more)
            live, seg = [], [CORE] + ans + more; continue
        if done: return thought[-400:], info          # ended without closing: the thought is the reply
        info["cuts"] += 1; K = R // 2
        last = used >= a.total or (arm == "note" and info["cuts"] >= 2)
        if arm in ("note", "notemany", "notebig"):
            text = detok(thought) if arm != "notebig" else detok(tail_at_line(thought, K))
            text = "Where I had got to:\n" + (text.strip()[-600:].lstrip() if arm != "notebig" else text.strip())
            prompt = tok(render(msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": CONTINUE}])); live = []
        elif arm == "resume":
            live = tail_at_line(thought, K); prompt = P
        elif arm == "headtail":
            h = head[:K // 4]; live = h + tok("\n\n...\n\n") + tail_at_line(thought, K - K // 4); prompt = P
        elif arm == "thinkbig":
            # The last half as the start of a new thought, with no message in the user's name.
            live = tok("Where I had got to:\n" + detok(tail_at_line(thought, K)).strip() + "\n\nNow the next step.\n\n"); prompt = P
        elif arm in HAND:
            if arm == "ownlate": thought_in = tail_at_line(thought, W - len(prompt) - 700)   # full window: its beginning makes room
            else: thought_in = thought
            ask = prompt + thought_in + CLOSE + tok(OWN if arm[:3] == "own" else turn.replace("@@U@@", HANDOFF))
            s, _ = gen(port, ask, max(64, min(600, W - len(ask))), seed); used += len(s); text = detok(s)
            info["notes"].append(text[:1500])
            if arm == "thinkhand": live = tok("Where I had got to:\n" + text.strip() + "\n\nNow the next step.\n\n"); prompt = P
            else:
                if arm in ("handtail", "owntail", "ownlate"): text = text.strip() + "\n\nThe last part of my reasoning before this handoff:\n" + detok(tail_at_line(thought, K // 2)).strip()
                prompt = tok(render(msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": "Continue the task from the handoff above."}])); live = []
        room = W - len(prompt) - len(live)
        if last:
            b = room - answer_room(room); s1, done = gen(port, prompt + live, b, seed + info["cuts"])
            used += len(s1); seg = s1
            if not done and CORE not in live + s1:
                s2, done = closed_then_answer(prompt, live + s1, room - b); used += len(s2); seg = s1 + [CORE] + s2
            elif not done:
                s2, done = gen(port, prompt + live + s1, room - b, seed); used += len(s2); seg = s1 + s2
        else:
            seg, done = gen(port, prompt + live, room - (700 if arm in EARLY else 0), seed + info["cuts"]); used += len(seg)

probs = json.load(open(a.problems))[:a.n]; si, sn = map(int, a.shard.split("/")); probs = probs[si::sn]
rows_f = open(f"{a.out}/rows.jsonl", "a"); lock = threading.Lock(); rows = []
def save(r):
    with lock: rows.append(r); rows_f.write(json.dumps(r) + "\n"); rows_f.flush()
left = lambda: a.limit_min * 60 - (time.time() - T0)

fulls = {}
if a.full:
    for l in open(a.full):
        r = json.loads(l); fulls[r["id"]] = r
def do_full(i, p):
    if p["id"] in fulls: return
    stats.gen = stats.prompt = stats.calls = 0; port = ports[i % len(ports)]; seed = 3407 + i; t = time.time()
    P = tok(render([{"role": "user", "content": p["q"] + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}]))
    ids, done = gen(port, P, a.total, seed); th, ans = split(ids); forced = False
    if ans is None and not done:
        forced = True; more, _ = gen(port, P + ids + CLOSE, 2048, seed); ans = more
    text = detok(ans or []); fulls[p["id"]] = dict(id=p["id"], ids=ids, done=done, P=len(P))
    r = dict(id=p["id"], arm="full", W=0, ok=number(text) == p["a"], got=number(text)[:40], want=p["a"], thought=len(th), forced=forced,
             gen=stats.gen, prompt=stats.prompt, secs=round(time.time() - t, 1), answer=text[-600:]); save(r)
    log("full", p["id"], r["ok"], "thought", r["thought"], "forced", forced, f"{len(ids)/(time.time()-t):.0f} tok/s")
def do_arm(i, p, W, arm):
    if left() < 300: return
    f = fulls[p["id"]]; stats.gen = stats.prompt = stats.calls = 0; port = ports[i % len(ports)]; t = time.time()
    ans, info = run_arm(port, arm, p, f["ids"], f["done"], W, 3407 + i); text = detok(ans or [])
    r = dict(id=p["id"], arm=arm, W=W, ok=number(text) == p["a"], got=number(text)[:40], want=p["a"], gen=stats.gen, prompt=stats.prompt,
             calls=stats.calls, secs=round(time.time() - t, 1), answer=text[-600:], **info); save(r)
    log(arm, W, p["id"], r["ok"], "cuts", info["cuts"], "forced", info["forced"], "gen", r["gen"])
def pool(jobs):
    with cf.ThreadPoolExecutor(a.slots * len(ports)) as ex:
        for f in [ex.submit(*j) for j in jobs]:
            try: f.result()
            except Exception as e: log("ERROR", type(e).__name__, str(e)[:300])
pool([(do_full, i, p) for i, p in enumerate(probs)])
json_f = open(f"{a.out}/fulls.jsonl", "w"); [json_f.write(json.dumps(v) + "\n") for v in fulls.values()]; json_f.close()
for W in map(int, a.windows.split(",")):
    cut = [(i, p) for i, p in enumerate(probs) if p["id"] in fulls and len(fulls[p["id"]]["ids"]) + fulls[p["id"]]["P"] > W]
    log(f"window {W}: {len(cut)} of {len(probs)} problems pass it")
    pool([(do_arm, i, p, W, arm) for i, p in cut for arm in a.arms.split(",")])
    full = {r["id"]: r for r in rows if r["arm"] == "full"}
    ids = [p["id"] for _, p in cut]
    print(f"\nW={W}  problems that pass the window: {len(ids)}\n{'arm':10} right  of  forced  cuts  tokens  prompt")
    for arm in ["full"] + a.arms.split(","):
        rs = [r for r in rows if r["arm"] == arm and r["id"] in ids and r["W"] in (0, W)]
        if rs: print(f"{arm:10} {sum(r['ok'] for r in rs):5} {len(rs):3} {sum(r['forced'] for r in rs):7} {sum(r.get('cuts',0) for r in rs)/len(rs):5.1f} {sum(r['gen'] for r in rs)/len(rs):7.0f} {sum(r['prompt'] for r in rs)/len(rs):7.0f}", flush=True)
for p in procs: p.terminate()
log("DONE")
