#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""qbench.py: engine-neutral OpenAI chat-API bench (llama.cpp llama-server and Strata on the same box, same prompts).

  qbench.py prep URL OUT.json        size the prompts with a running llama-server's /tokenize (exact Qwen4 token counts)
  qbench.py run PLAN.json OUTDIR [--only A,B] [--rounds N] [--scen s1,s2]

plan = {"prompts": "prompts.json", "rounds": 3, "scenarios": [...],
        "arms": [{"name": "p_m2", "cmd": [...], "env": {...}, "port": 18431, "health": "/health", "ready_s": 900,
                  "extra_body": {...}, "stop": [...optional cmd run after the kill...]}]}
Arms are rotated per round (round r starts at arm r mod n); every launch is a fresh server (own process group, killed by its pgid).
Per request: stream=True, client clock: ttft = first content/reasoning token, decode tok/s = (n - 1) / (t_end - t_first) with
n = usage.completion_tokens (fallback: streamed chunks); prefill tok/s = prompt_tokens / ttft. llama.cpp's own timings are kept too.
Scenarios (same text for every arm in a round, different text per round):
  pp512 / pp8k            prompt of 512 / 8192 tokens, 2 tokens out (prefill only)
  d0 / d3k5 / d16k / d64k  wiki fill of 0 / 3500 / 16000 / 64000 tokens + "write an original story" (no copying), 256 tokens out
  chat                    3 turns (cmbench chat), 128 tokens out each
  agent                   4 turns with prefix reuse ~11k + 3.6k + 6.4k + 2.5k (cmbench agent), 384 tokens out each
  copy                    3.5k-token code file + "rewrite it with docstrings", 256 tokens out (copy-heavy: n-gram drafting helps)
Rows -> OUTDIR/rows.jsonl; server logs OUTDIR/srv_<arm>_r<round>.log."""
import hashlib, json, os, random, signal, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STORY = ["a lighthouse keeper who finds a map in a bottle", "a chess club in a small mountain town", "an engineer who restores old clocks",
         "a botanist cataloguing plants on a remote island", "two rival bakers preparing for a festival", "a cartographer lost in a desert"]
DEPTHS = {"d0": 0, "d3k5": 3500, "d16k": 16000, "d64k": 64000}
PP = {"pp512": 512, "pp8k": 8192, "pp8kw": 8192, "pp32k": 32768, "pp64k": 65536, "pp60k": 60000}   # fair_r141: pp64k / d64k built in run() from four rounds' d16k text   # fair1218: pp32k is built in run() from two rounds of d16k text (prompt_tokens is what counts)
QUALP = ["What is the capital of Australia? Answer in one sentence.",
         "Compute 17 * 23 and show the arithmetic in two short steps.",
         "Write a Python function is_prime(n) with a docstring.",
         "Translate to French: The library opens at nine and closes at five.",
         "List three differences between TCP and UDP as short bullet points."]
NDEC = int(os.environ.get("QB_NDEC", "256"))  # decode tokens for d0 / d16k (h2hf: 192)


def words(seed, n_tok):
    rnd = random.Random(seed)
    vocab = ("def class return import self value index buffer tensor layer expert cache prompt token decode result "
             "config device memory stream kernel batch offset length update check error state queue thread worker "
             "file path read write open close parse format string number list dict append extend sort filter map").split()
    out, chars, i, target = [], 0, 0, int(n_tok * 3.1)
    while chars < target:
        i += 1
        f = "_".join(rnd.choice(vocab) for _ in range(2))
        line = "    def %s_%d(self, %s, %s):\n        return self.%s(%s) + %d\n" % (
            f, i, rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.randint(0, 9999))
        out.append(line); chars += len(line)
    return "".join(out)


def http(url, body=None, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


# ------------------------------------------------------------------ prep: exact token sizes
def prep(url, out):
    wiki = open(os.path.join(HERE, "wiki_full.txt")).read()

    def ntok(s):
        return len(http(url + "/tokenize", {"content": s})["tokens"])

    def cut(start, n):
        # chars for n tokens starting at char offset start (binary search on the length)
        lo, hi = n * 2, n * 6
        while ntok(wiki[start:start + hi]) < n:
            hi *= 2
        while hi - lo > 16:
            mid = (lo + hi) // 2
            if ntok(wiki[start:start + mid]) < n:
                lo = mid
            else:
                hi = mid
        return wiki[start:start + hi]

    P = {"rounds": []}
    for r in range(6):
        rnd = random.Random(1000 + r)
        R = {}
        for k, n in list(PP.items()) + [(k, v) for k, v in DEPTHS.items() if v]:
            st = rnd.randrange(0, len(wiki) - n * 7)
            R[k] = cut(st, n)
            print("round", r, k, n, len(R[k]), flush=True)
        R["story"] = STORY[r % len(STORY)]
        R["copy"] = words(500 + r, 3500)
        R["chat_seed"] = 11 + r
        R["agent_seed"] = 21 + 10 * r
        P["rounds"].append(R)
    json.dump(P, open(out, "w"))


# ------------------------------------------------------------------ run
class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True); self.pid = pid; self.stop = False; self.vram = 0; self.rss = 0

    def run(self):
        while not self.stop:
            try:
                o = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout.split()
                if o:
                    self.vram = max(self.vram, int(o[0]))
                tot = 0
                for p in os.listdir("/proc"):
                    if p.isdigit():
                        try:
                            if os.getpgid(int(p)) == self.pid:
                                for ln in open("/proc/%s/status" % p):
                                    if ln.startswith("VmRSS:"):
                                        tot += int(ln.split()[1]) // 1024
                        except Exception:
                            pass
                self.rss = max(self.rss, tot)
            except Exception:
                pass
            time.sleep(1.0)


def chat(port, messages, max_tokens, extra):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_p": 1, "seed": 1, "stream": True,
            "stream_options": {"include_usage": True}}
    body.update(extra or {})
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); t_first = None; t_last = None; chunks = 0; text = []; usage = None; timings = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            d = ln[5:].strip()
            if d == "[DONE]":
                break
            try:
                j = json.loads(d)
            except Exception:
                continue
            if j.get("usage"):
                usage = j["usage"]
            if j.get("timings"):
                timings = j["timings"]
            for c in j.get("choices") or []:
                de = c.get("delta") or {}
                s = (de.get("content") or "") + (de.get("reasoning_content") or "")
                if s:
                    now = time.time()
                    if t_first is None:
                        t_first = now
                    t_last = now; chunks += 1; text.append(s)
    t_end = time.time()
    txt = "".join(text)
    n = (usage or {}).get("completion_tokens") or chunks
    npr = (usage or {}).get("prompt_tokens")
    ttft = (t_first or t_end) - t0
    dec = (n - 1) / max(1e-6, (t_last or t_end) - t_first) if (t_first and n > 1 and t_last and t_last > t_first) else None
    row = {"ttft": round(ttft, 4), "n": n, "chunks": chunks, "n_prompt": npr, "dec": round(dec, 2) if dec else None,
           "pp": round(npr / ttft, 1) if npr and ttft > 0 else None, "wall": round(t_end - t0, 3),
           "sha": hashlib.sha1(txt.encode()).hexdigest()[:8], "head": txt[:80], "text": txt}
    if timings:
        row["srv_pp"] = timings.get("prompt_per_second"); row["srv_dec"] = timings.get("predicted_per_second")
        row["srv_n_prompt"] = timings.get("prompt_n"); row["srv_n"] = timings.get("predicted_n")
        if "draft_n" in timings:
            row["draft_n"] = timings.get("draft_n"); row["draft_acc"] = timings.get("draft_n_accepted")
    return row, txt


MANYP = ['how a heat pump works', 'the causes of the French Revolution', 'a Python function that merges two sorted lists, with tests', 'a short story about a lighthouse keeper', 'the difference between TCP and UDP', 'a recipe for lentil soup', 'how vaccines train the immune system', 'a SQL query for the top 3 customers per month', 'the rules of chess for a beginner', 'why the sky is blue', 'a cover letter for a gardener', 'how to change a bicycle tyre', 'the plot of Hamlet in simple words', 'a C program that reverses a linked list', 'the water cycle', 'how interest rates affect house prices', 'a travel plan for three days in Lisbon', 'the proof that the square root of 2 is irrational', 'a poem about winter rain', 'how a compiler turns code into machine code', 'the main ideas of stoicism', 'a JavaScript debounce function with comments', 'the life of Marie Curie', 'how to train for a first marathon', 'the difference between RNA and DNA', 'a bash script that finds duplicate files', 'how sourdough bread rises', 'the history of the bicycle', 'a dialogue between a teacher and a curious pupil about gravity', 'how a transformer language model works', 'the pros and cons of remote work', 'a Rust struct for a bank account with methods', 'how volcanoes form', 'a product description for a wooden chair', 'the basics of music harmony', 'how public key cryptography works', 'an explanation of inflation for a child', 'a regular expression for dates, step by step', 'the migration of the Arctic tern', 'how to write a clear email to a busy manager', 'the design of a small vegetable garden', 'a Go program that serves files over HTTP', 'how the human eye sees colour', 'the story of the Suez Canal', 'a study plan for learning Spanish', 'how noise cancelling headphones work', 'a unit test for a stack class in Java', 'the ethics of self-driving cars', 'how a lock on a canal works', 'the causes of the First World War', 'a Python class for a deck of cards, with tests', 'a short scene in a crowded lift', 'the difference between HTTP and FTP', 'a recipe for apple pie', 'how a battery stores energy', 'a SQL query that finds missing invoices', 'the rules of tennis for a beginner', 'why leaves turn red in autumn', 'a complaint letter about a late parcel', 'how to paint a window frame', 'the plot of Don Quixote in simple words', 'a C function that counts words in a file', 'the carbon cycle', 'how exchange rates affect holidays', 'a travel plan for two days in Prague', 'the proof that there are infinitely many primes', 'a poem about an old harbour', 'how a database index speeds up a search', 'the main ideas of utilitarianism', 'a JavaScript countdown timer with comments', 'the life of Ada Lovelace', 'how to prepare for a job interview', 'the difference between a virus and a bacterium', 'a bash script that renames photos by date', 'how cheese is made', 'the history of the umbrella', 'a dialogue between a baker and a tax inspector', 'how a search engine ranks pages', 'the pros and cons of living on a boat', 'a Rust function that parses a temperature', 'how earthquakes are measured', 'a product description for a woollen scarf', 'the basics of black and white photography', 'how a zip file gets smaller', 'an explanation of taxes for a child', 'a regular expression for phone numbers, step by step', 'the life of the honey bee', 'how to give a short speech at a wedding', "the design of a children's playground", 'a Go program that counts lines of code', 'how the human ear hears a chord', 'the story of the Panama Canal', 'a study plan for learning the piano', 'how a refrigerator stays cold', 'a unit test for a queue class in Java', 'the ethics of zoos']


# ---- ASKS (scripts/fair_1223/sync_asks.py writes this block into every kit)
ASKS_V = 2   # 1 = until 12-23: the 0 and the 16K cell of a round asked for the same story, and the n-gram drafter drafted from its own earlier reply
ASKS = {"d0": ["Write an original story of about 600 words about {}.", ["a young baker who enters a bread contest", "a retired pilot who builds a small boat", "a night nurse who finds a stray dog", "a village postman who loses his bicycle", "a tired painter who moves to an island", "a quiet tailor who sews a flag"]], "d3k5": ["Leave the text above alone and write a diary entry of some 500 words by {}.", ["a sailor on his first long voyage", "a teacher on her last school day", "a miner on a cold winter morning", "a student in a noisy new city", "a nurse on a quiet Sunday night", "a farmer during a very dry summer"]], "d16k": ["Ignore what stands above. Compose a long letter, roughly 600 words, in which {}.", ["a captain asks his brother for a loan", "a widow thanks the doctor of her town", "a farmer complains to the mayor about noise", "a sailor tells his mother about a storm", "a grandfather explains his garden to a child", "a baker offers his shop to a cousin"]], "d64k": ["None of that matters now. Draft a radio play of around 600 words set in {}.", ["a small airport during heavy fog", "an empty theatre after the show", "a mountain hut during a storm", "a quiet museum late at night", "a narrow lift stuck between floors", "a fishing boat at first light"]], "chat1": ["Explain step by step how {}, and add one small worked example.", ["a bank works out compound interest", "a baker scales a bread recipe", "a doctor reads a blood test", "a tailor measures a new suit", "a farmer plans his crop rotation", "a builder checks a wall for damp"]], "chat2": ["Thanks. Now something else: compare {} and say which one you would choose.", ["wooden and metal garden fences", "cotton and wool winter blankets", "gas and electric kitchen stoves", "trains and buses for daily travel", "glass and plastic water bottles", "gravel and concrete garden paths"]], "chat3": ["Good. A last and quite different question: give me five practical tips for {}.", ["keeping bees in a small town", "learning to swim as an adult", "packing a bag for cold weather", "drawing faces with a soft pencil", "saving water in an old house", "speaking in front of a crowd"]]}


def ask(cell, R):
    """the question of this cell in this round (R["_r"]); a seventh round or a caller without a round number fails"""
    t, x = ASKS[cell]; return t.format(x[R["_r"]])
# ---- END ASKS



def long_prompt(P, i):
    """about 59,000 tokens: the 16K texts of four rounds in an order no other cell of this round starts with, cut so that it fits 65,536 tokens of context"""
    n = len(P["rounds"]); t = "\n\n".join(P["rounds"][(i + k) % n]["d16k"] for k in (2, 3, 0, 1)); return "Long reading test, copy number %d of this evening. The stories below are printed four times, one after another.\n\n" % (i + 41) + t[:int(len(t) * 0.92)]   # 12-27 06:20: all rounds hold the SAME 16K text, so without a line of its own at the start half of this prompt came from the cache of the 32K cell

def scenario(port, name, R, extra):
    rows = []
    if name in PP:
        txt = R[name]
        msg = [{"role": "user", "content": txt + "\n\nReply with one word."}]
        row, _ = chat(port, msg, 2, extra); row["turn"] = 0; rows.append(row)
    elif name in DEPTHS:
        fill = R.get(name, "")
        msg = [{"role": "user", "content": (fill + "\n\n" + ask(name, R)) if fill else ask(name, R)}]
        row, _ = chat(port, msg, NDEC, extra); row["turn"] = 0; rows.append(row)
    elif name == "copy":
        msg = [{"role": "user", "content": "File util.py:\n" + R["copy"] + "\nRewrite util.py in full, adding a one-line docstring to every function."}]
        row, _ = chat(port, msg, 256, extra); row["turn"] = 0; rows.append(row)
    elif name in ("chat", "agent", "chateos"):
        if name == "chateos":   # R13: 3 short questions, replies end on EOS (max_tokens far above the natural length)
            turns = [("In two sentences, what is a hash map?", 1536), ("In two sentences, how does it handle collisions?", 1536),
                     ("Give one sentence on when to prefer a tree map.", 1536)]
        elif name == "chat":
            turns = [(ask(c, R), 128) for c in ("chat1", "chat2", "chat3")]
        else:
            s = R["agent_seed"]
            sys_p = "You are a coding agent. Read the repository files below and answer precisely.\n"
            turns = [(sys_p + "File a.py:\n" + words(s, 11000) + "\nTask: list the three functions most likely to be buggy and why.", 384),
                     ("Tool output (grep results):\n" + words(s + 1, 3600) + "\nNow propose a patch for the first one.", 384),
                     ("File b.py:\n" + words(s + 2, 6400) + "\nUpdate the patch so it also covers b.py.", 384),
                     ("Test log:\n" + words(s + 3, 2500) + "\nThe tests fail. Explain why and fix the patch.", 384)]
        msgs = []
        for i, (u, n) in enumerate(turns):
            msgs.append({"role": "user", "content": u})
            row, txt = chat(port, msgs, n, extra); row["turn"] = i; rows.append(row)
            msgs.append({"role": "assistant", "content": txt})
    elif name == "many":   # 12-23: 16 other short prompts per round, 96 tokens each. With a drafter tok/s depends on the text, and greedy texts differ between engines: d0 / d16k / chat alone are five texts a round
        for i, q in enumerate(MANYP[16 * R["_r"]:][:16]):
            row, _ = chat(port, [{"role": "user", "content": "Write about " + q + "."}], 96, extra); row["turn"] = i; rows.append(row)
    elif name == "qual":   # basalt1216: 5 fixed short prompts (same for every arm and round), greedy, for a text sanity / identity check
        for i, q in enumerate(QUALP):
            row, _ = chat(port, [{"role": "user", "content": q}], 160, extra); row["turn"] = i; rows.append(row)
    for row in rows: row["asks"] = ASKS_V
    return rows


def health(port, path, key=None):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=5) as r:
            if r.status != 200:
                return False
            if not key:
                return True
            return bool(json.loads(r.read().decode("utf-8", "replace")).get(key))
    except Exception:
        return False


# fair1218 warm-ups (plans/r14_gate_bundles.md harness rule), never recorded:
# 1) Studio's own load-time request for U arms ("studio_warm": true): unsloth studio llama_cpp.py _warm_moe_cache, sent only when
#    the argv carries --moe-cache-mib (Studio's own condition), POST /completion, prompt = _MOE_CACHE_WARMUP_PROMPT, n_predict 1.
# 2) every arm: the Strata standard-v1 warm-up fixture (terminal/bench/prompts/standard-v1/requests/warmup.json, BENCHMARK_PROTOCOL.md
#    lines 96-111): one chat request, seed 1, 128 tokens out, through the arm's own OpenAI endpoint.
STUDIO_WARM_PROMPT = (
    "The history of the printing press shows how a single technical change can reshape a "
    "society. Before movable type, books were copied by hand, which made them rare, costly "
    "and often inconsistent. Once presses spread across European cities in the late fifteenth "
    "century, printers produced bibles, grammars, calendars, legal codes and pamphlets in "
    "large numbers. Literacy rose, scholars compared identical editions, and new ideas moved "
    "faster than any authority could control. Merchants used printed tables for prices and "
    "distances, while governments learned to publish laws and taxes in standard forms. The "
    "same pattern appears with later inventions such as the telegraph, the radio and the "
    "internet: a cheaper way to copy and send information changes who can learn, who can "
    "argue in public, and how quickly a mistake or a discovery travels. Summarize this "
    "paragraph in one sentence.")
STRATA_WARM = [{"role": "user", "content": "[case warmup]\nExplain how a hash table finds a value, including collisions and one small example."}]


def warmups(arm, port, extra, lf):
    if arm.get("studio_warm"):
        if any(str(a) == "--moe-cache-mib" or str(a).startswith("--moe-cache-mib=") for a in arm["cmd"]):
            t = time.time()
            try:
                http("http://127.0.0.1:%d/completion" % port, {"prompt": STUDIO_WARM_PROMPT, "n_predict": 1, "temperature": 0.0,
                                                               "cache_prompt": False, "stream": False}, timeout=120)
                lf.write("[qbench] warmup studio: _warm_moe_cache request sent, %.2f s\n" % (time.time() - t))
            except Exception as e:
                lf.write("[qbench] warmup studio: FAILED %s\n" % str(e)[:200])
        else:
            lf.write("[qbench] warmup studio: not sent (no --moe-cache-mib in the argv: Studio skips it too)\n")
    t = time.time()
    try:
        row, _ = chat(port, STRATA_WARM, 128, dict(extra, seed=1))
        lf.write("[qbench] warmup strata-bench fixture: %s tokens, %.2f s\n" % (row.get("n"), time.time() - t))
    except Exception as e:
        lf.write("[qbench] warmup strata-bench fixture: FAILED %s\n" % str(e)[:200])
    lf.flush()


# ---- SAME PROMPT (scripts/fair_1223/sync_asks.py writes this block into every kit)
SAME_V = 1   # 12-24: every engine gets the same text for the same question. Until then ours and ggml-org's asked Muse for reasoning strength 256, Inkling and NemoChonk for high; Strata and PolyStrata turn "thinking off" into 8, 0 and none
SAME = {"muse": {"enable_thinking": False, "reasoning_effort": "low", "current_date": ""}, "ink": {"enable_thinking": False, "reasoning_effort": "none"}, "nemo": {"enable_thinking": False, "reasoning_effort": "none"}}   # checked against Strata 0.2.39's own renderer


def same_prompt(arm):
    """the arm with the request (and, for llama.cpp, the template file) that makes every engine read the same text; models without a reasoning level stay as they are"""
    c = [str(x) for x in arm["cmd"]]; t = " ".join(c).lower(); m = "muse" if "glimmer" in t or "mg30" in t else "ink" if "inkling" in t or "_ink_" in t or "_ink." in t else "nemo" if "nemochonk" in t or "_nemo_" in t or "_nemo." in t else None
    if not m: return arm
    arm = dict(arm); kw = dict((arm.get("extra_body") or {}).get("chat_template_kwargs") or {})
    if "llama-server" in os.path.basename(c[0]) or "basalt" in os.path.basename(c[0]): kw.update(SAME[m])
    else: kw["enable_thinking"] = False   # Strata and PolyStrata map it themselves
    arm["extra_body"] = dict(arm.get("extra_body") or {}, chat_template_kwargs=kw)
    if m in ("ink", "nemo") and "llama-server" in os.path.basename(c[0]):
        f = os.path.join(HERE, m + "_nothink.jinja")
        if not os.path.exists(f): raise RuntimeError("the kit lacks " + f)
        if "--chat-template-file" in c: i = c.index("--chat-template-file"); c = c[:i] + c[i + 2:]
        arm["cmd"] = c + ["--chat-template-file", f]
    if "llama-server" not in os.path.basename(c[0]):   # Python engines: a small hook writes what their template gave, only while the flag file exists
        d = os.path.join(HERE, "spy"); os.makedirs(d, exist_ok=True); open(os.path.join(d, "sitecustomize.py"), "w").write(SPY)
        arm["env"] = dict(arm.get("env") or {}, QB_SPY=d, PYTHONPATH=os.pathsep.join([d] + [x for x in [(arm.get("env") or {}).get("PYTHONPATH") or os.environ.get("PYTHONPATH")] if x]))
    return arm


SPY = r'''
import json, os, sys
def _hook():
    d = os.environ.get("QB_SPY")
    if not d: return
    import importlib.abc, importlib.util
    def log(via, t):
        try:
            if os.path.exists(os.path.join(d, "on")): open(os.path.join(d, "seen.jsonl"), "a", encoding="utf-8").write(json.dumps({"via": via, "text": t}) + "\n")
        except Exception: pass
    def wrap(mod):
        C = mod.Template; r = C.render
        def render(self, *a, **k):
            t = r(self, *a, **k); log("template", t); m = sys.modules.get("__main__"); S = getattr(m, "Service", None); f = getattr(S, "render_prompt", None)
            if f is not None and not getattr(f, "_spy", 0):   # Strata, PolyStrata: the text after their own last changes
                def g(self, *a, **k): x = f(self, *a, **k); log("engine", x); return x
                g._spy = 1
                try: S.render_prompt = g
                except Exception: pass
            return t
        C.render = render
    class Find(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "jinja2.environment": return None
            sys.meta_path.remove(self); s = importlib.util.find_spec(name); e = s.loader.exec_module
            def ex(m): e(m); wrap(m)
            s.loader.exec_module = ex; return s
    sys.meta_path.insert(0, Find())
try: _hook()
except Exception: pass
'''


def prompt_seen(arm, port, extra):
    """one untimed question: how many tokens this engine counted, and the first 400 and last 200 characters of the text it really got (llama.cpp and basalt: /apply-template, others: the hook)"""
    msg = [{"role": "user", "content": "Which day comes after Monday?"}]; row = {"status": "prompt", "via": None}; d = (arm.get("env") or {}).get("QB_SPY"); t = None
    try:
        if d:
            for f in ("on", "seen.jsonl"):
                if os.path.exists(os.path.join(d, f)): os.remove(os.path.join(d, f))
            open(os.path.join(d, "on"), "w").close()
        for _ in range(2 if d else 1): r, _x = chat(port, msg, 1, extra)   # twice: the hook finds the engine's own render function during the first one
        row["n_prompt"] = r.get("n_prompt")
        try: t = http("http://127.0.0.1:%d/apply-template" % port, dict(extra or {}, messages=msg)).get("prompt"); row["via"] = "apply-template"
        except Exception: pass
        if not t and d and os.path.exists(os.path.join(d, "seen.jsonl")):
            L = [json.loads(x) for x in open(os.path.join(d, "seen.jsonl"), encoding="utf-8")]; L = [x for x in L if "after Monday" in x["text"]]; L = [x for x in L if x["via"] == "engine"] or L
            if L: t = L[-1]["text"]; row["via"] = "hook, " + L[-1]["via"]
    except Exception as e: row["err"] = str(e)[:200]
    finally:
        if d and os.path.exists(os.path.join(d, "on")): os.remove(os.path.join(d, "on"))
    if t:
        for b in ("<|begin_of_text|>", "<bos>"): t = t[len(b):] if t.startswith(b) else t
        if t.startswith("<s>"): t = t[3:]
        row.update(first=t[:400], last=t[-200:], chars=len(t), sha=hashlib.sha1(t.encode()).hexdigest()[:8])
    print("PROMPT", arm["name"], row.get("n_prompt"), "tokens", row.get("sha"), row["via"], "|", repr((t or "")[:400]), "...", repr((t or "")[-200:]), flush=True); return row
# ---- END SAME PROMPT


def launch(arm, out, rnd, P, scens, rows_f):
    arm = same_prompt(arm)   # kit: the same text for every engine
    log = os.path.join(out, "srv_%s_r%d.log" % (arm["name"], rnd))
    env = dict(os.environ); env.update({k: str(v) for k, v in (arm.get("env") or {}).items()})
    port = arm.get("port", 18431)
    lf = open(log, "w")
    if arm.get("pre"):  # e.g. page-cache warm-up of the arm's model files (not timed)
        tp = time.time(); subprocess.run(arm["pre"], timeout=1800); lf.write("[qbench] pre %.1f s\n" % (time.time() - tp)); lf.flush()
    # stale-server / foreign-GPU-use guard: the port must be free and the GPU idle before the launch (12-08 void-run lesson)
    tw = time.time(); stale = False
    while time.time() - tw < 180:
        busy = port and health(port, arm.get("health", "/health"))
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split(",")
            mem, util = int(q[0]), int(q[1])
        except Exception:
            mem, util = -1, -1
        if os.environ.get("QB_NO_GPU_GUARD") == "1":   # fair1218 local dry run only (shared host GPU)
            mem, util = 0, 0
        if not busy and mem < 1500 and util < 10:
            break
        stale = True; time.sleep(5)
    lf.write("[qbench] pre-launch gpu mem %s MiB util %s%% port_busy %s waited %.0f s\n" % (mem, util, busy, time.time() - tw)); lf.flush()
    if stale and (busy or mem >= 1500 or util >= 10):
        rows_f.write(json.dumps({"arm": arm["name"], "round": rnd, "status": "stale_gpu_or_port", "mem": mem, "util": util, "port_busy": bool(busy)}) + "\n"); rows_f.flush()
        lf.close(); return
    t0 = time.time()
    p = subprocess.Popen(arm["cmd"], stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=arm.get("cwd"))
    smp = Sampler(p.pid); smp.start()
    base = {"arm": arm["name"], "round": rnd, "pid": p.pid}
    ok = False
    pf = arm.get("port_file")
    if pf and os.path.exists(pf):
        os.remove(pf)
    while time.time() - t0 < arm.get("ready_s", 900):
        if p.poll() is not None:
            break
        if pf:
            if not os.path.exists(pf):
                time.sleep(1); continue
            port = int(open(pf).read().strip() or 0)
        if port and health(port, arm.get("health", "/health"), arm.get("health_key")):
            ok = True; break
        time.sleep(1)
    load_s = time.time() - t0
    if not ok:
        rows_f.write(json.dumps(dict(base, status="no_server", rc=p.poll(), load_s=round(load_s, 1))) + "\n"); rows_f.flush()
    else:
        R = P["rounds"][rnd % len(P["rounds"])]
        extra = arm.get("extra_body") or {}
        warmups(arm, port, extra, lf)
        rows_f.write(json.dumps(dict(base, **prompt_seen(arm, port, extra))) + "\n"); rows_f.flush()
        if os.environ.get("QB_WARM_PP8K") == "1" and "pp8k" in scens:   # release gate: one untimed long prompt per launch, from ANOTHER
            try:                                                         # round's text (no prompt-cache prefix reuse with the timed one)
                Rw = P["rounds"][(rnd + 1) % len(P["rounds"])]
                scenario(port, "pp8k", Rw, extra)
            except Exception as e:
                print("pp8k warmup failed", arm["name"], e, flush=True)
        for s in scens:
            try:
                for row in scenario(port, s, R, extra):
                    rows_f.write(json.dumps(dict(base, status="ok", scen=s, load_s=round(load_s, 1), **row)) + "\n"); rows_f.flush()
            except Exception as e:
                rows_f.write(json.dumps(dict(base, status="req_error", scen=s, err=str(e)[:200], alive=p.poll() is None)) + "\n"); rows_f.flush()
                if p.poll() is not None:
                    break
    smp.stop = True
    time.sleep(1.2)
    rows_f.write(json.dumps(dict(base, status="peak", vram_mib=smp.vram, rss_mib=smp.rss, load_s=round(load_s, 1))) + "\n"); rows_f.flush()
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(30)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    if arm.get("stop"):
        subprocess.run(arm["stop"], env=env, timeout=120, stdout=lf, stderr=subprocess.STDOUT)
    lf.close()
    time.sleep(3)


def run(plan_path, out, only=None, rounds=None, scen=None):
    plan = json.load(open(plan_path))
    P = json.load(open(plan.get("prompts") or os.path.join(HERE, "prompts.json")))
    for i, Ri in enumerate(P["rounds"]):   # fair1218 pp32k: the NEXT round's d16k text + this round's (~32K Qwen4 tokens), so it shares no prefix with this round's d16k prompt
        Ri.setdefault("pp60k", long_prompt(P, i))
        Ri.setdefault("pp8kw", P["rounds"][(i + 2) % len(P["rounds"])]["pp8k"])   # 12-29, as the NVIDIA kit: last cell of a start, a text it has not seen
        n_r = len(P["rounds"])
        if "pp64k" not in Ri and all("d16k" in P["rounds"][j] for j in range(n_r)):   # fair_r141: ~65K tokens from the four rounds' d16k text
            Ri["pp64k"] = "\n\n".join(P["rounds"][(i + k) % n_r]["d16k"] for k in (2, 3, 0, 1))   # prefix R[i+2]: no same-round scenario starts with it
            Ri["d64k"] = "\n\n".join(P["rounds"][(i + k) % n_r]["d16k"] for k in (3, 2, 1, 0))   # other order: no shared prefix with pp64k
        if "pp32k" not in Ri and "d16k" in Ri:
            Ri["pp32k"] = P["rounds"][(i + 1) % len(P["rounds"])]["d16k"] + "\n\n" + Ri["d16k"]
    arms = [a for a in plan["arms"] if not only or a["name"] in only]
    scens = scen or plan.get("scenarios") or ["pp512", "pp8k", "d0", "d3k5", "d16k", "d64k", "chat", "agent", "copy"]
    os.makedirs(out, exist_ok=True)
    rf = open(os.path.join(out, "rows.jsonl"), "a")
    n = rounds or plan.get("rounds", 3)
    r0 = plan.get("round0", 0)
    for r in range(r0, r0 + n):
        order = arms[r % len(arms):] + arms[:r % len(arms)]
        for a in order:
            print(time.strftime("%H:%M:%S"), "round", r, "arm", a["name"], flush=True)
            launch(a, out, r, P, scens, rf)
    print("=== QBENCH DONE ===", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        prep(a[1], a[2])
    else:
        only = a[a.index("--only") + 1].split(",") if "--only" in a else None
        rounds = int(a[a.index("--rounds") + 1]) if "--rounds" in a else None
        scen = a[a.index("--scen") + 1].split(",") if "--scen" in a else None
        run(a[1], a[2], only, rounds, scen)
