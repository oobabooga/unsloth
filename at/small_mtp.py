# Row 1252, prompts, copying and writing: MTP of models below 3B on a T4 with 1 and 4 chats, and on the processor alone. Public server, Studio's flags
import subprocess, os, time, json, glob, re, urllib.request, statistics as st, threading
R = "/tmp/r1252"; os.makedirs(R, exist_ok=True); pass
def sh(c): return subprocess.run(["bash", "-c", c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace").stdout
print(sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; nproc; lscpu | grep 'Model name'"), flush=True)
T = "https://github.com/unslothai/llama.cpp/releases/download/b13729-mix-8561dd4/app-b13729-mix-8561dd4-linux-x64-"
BK = {}
for a in ("rocm-gfx1151", "vulkan"):
    print(a, sh(f"mkdir -p {R}/{a}; cd {R}/{a}; curl -sfL --retry 5 {T}{a}.tar.gz | tar xz; find . -name llama-server")[-300:], flush=True)
    g = glob.glob(f"{R}/{a}/**/llama-server", recursive=True)
    if g: BK[a] = g[0]; print(sh(f"LD_LIBRARY_PATH={os.path.dirname(g[0])}:$LD_LIBRARY_PATH {g[0]} --list-devices 2>&1 | tail -5"), flush=True)
import random
HF = {"q2b_q4": ("Qwen3.5-2B-MTP-GGUF", "Qwen3.5-2B-UD-Q4_K_XL.gguf"), "own_2b_q8": ("Qwen3.5-2B-MTP-GGUF", "Qwen3.5-2B-Q8_0.gguf"), "q08b_q4": ("Qwen3.5-0.8B-MTP-GGUF", "Qwen3.5-0.8B-UD-Q4_K_XL.gguf"), "q08b_q8": ("Qwen3.5-0.8B-MTP-GGUF", "Qwen3.5-0.8B-Q8_0.gguf")}
def get(r, f):
    o = f"{R}/{r}/{f}"
    if not os.path.exists(o): os.makedirs(os.path.dirname(o), exist_ok=True); sh(f"curl -sfL --retry 8 -o {o} https://huggingface.co/unsloth/{r}/resolve/main/{f}")
    return o
def free(): return 0
WORDS = "river stone garden window letter summer bridge winter candle market forest silver engine harbor pencil mirror".split()
def text(seed, n): q = random.Random(seed); return " ".join(q.choice(WORDS) for _ in range(n))
NG = "ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64".split()
def first(prompt):
    # time to the first word as a user sees it (streamed), and the server's own prompt speed
    q = urllib.request.Request("http://127.0.0.1:18091/completion", json.dumps(dict(prompt=prompt, n_predict=8, temperature=0, ignore_eos=True, cache_prompt=False, stream=True)).encode(), {"Content-Type": "application/json"}); t = time.time(); f = None; tm = {}
    with urllib.request.urlopen(q, timeout=1200) as r:
        for line in r:
            if not line.startswith(b"data: ") or b"[DONE]" in line: continue
            d = json.loads(line[6:])
            if f is None and d.get("content"): f = time.time() - t
            tm = d.get("timings") or tm
    return f, tm["prompt_n"], tm["prompt_per_second"]
import heapq, textwrap, inspect, difflib
import argparse, csv, zipfile, calendar, string, shlex, fnmatch, configparser, pprint, statistics, fractions, tarfile, sched, bisect, gettext, optparse, cmd, imaplib, mailbox, poplib, tokenize, ast
def plain(t): return " ".join(re.sub(r"[^\x20-\x7e]", " ", t).split()[:260])
def typo(t, seed):
    w = t.split(); q = random.Random(seed)
    for k in q.sample([k for k, z in enumerate(w) if z.isalpha() and len(z) > 5], 6): z = w[k]; w[k] = z[:2] + z[3] + z[2] + z[4:]
    return " ".join(w)
DOC = [plain(t) for t in (statistics.__doc__, optparse.__doc__ + inspect.getdoc(argparse), inspect.getdoc(tarfile.TarFile.extractall) + inspect.getdoc(string.Template) + inspect.getdoc(difflib.SequenceMatcher), inspect.getdoc(difflib.Differ) + inspect.getdoc(difflib.HtmlDiff), inspect.getdoc(configparser), inspect.getdoc(argparse.ArgumentParser) + inspect.getdoc(subprocess.Popen), inspect.getdoc(cmd) + inspect.getdoc(sched), heapq.__about__)]
SRC = [(o, x, y) for o, x, y in ((textwrap.TextWrapper._wrap_chunks, "cur_line", "row"), (heapq.merge, "iterables", "sources"), (csv.Sniffer._guess_quote_and_delimiter, "matches", "found"), (shlex.shlex.read_token, "nextchar", "ch"), (calendar.TextCalendar.formatyear, "theyear", "year_no"), (string.Formatter._vformat, "result", "parts"), (difflib.SequenceMatcher.find_longest_match, "besti", "best_a"), (heapq.nsmallest, "elem", "item"))]
PIECES = [("text", "Fix the spelling in this text. Change nothing else. Reply with the corrected text only.\n\n" + typo(t, i), t, 700) for i, t in enumerate(DOC)]
for o, x, y in SRC:
    c = inspect.getsource(o); w = re.sub(r"\b%s\b" % x, y, c); PIECES.append(("code", "Rename the variable %s to %s in this Python code. Change nothing else. Reply with the whole code only.\n\n%s" % (x, y, c), w, 1400))
WRITE = [("class", "Write a Python class for a bank account with deposit, withdraw and a transaction history, with docstrings."), ("story", "Write a short story about a lighthouse keeper who finds a message in a bottle."), ("facts", "Explain how a refrigerator works, step by step, for a school class."), ("mail", "Write a friendly email to a landlord about a broken heater."), ("sql", "Write SQL to create tables for a small library and five example queries."), ("list", "Give me a packing list for a week of hiking, with a reason for each item.")]
print("pieces", [(k, len(w.split())) for k, _, w, _ in PIECES], flush=True)
MTP = "--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic".split()
KN = "--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64".split()
ARMS = {"ngram": ["--spec-type", "ngram-mod", *KN], "mtp": MTP, "both": ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "2", *KN, "--spec-draft-sampling", "probabilistic"]}
# what Studio starts for Qwen3.5-4B with a head that shares the model's matrices: 64 matching tokens, 128 shared rows, 16 copied tokens more, the head reads 2,048 tokens of a prompt and keeps 8,192
ARMS["join"] = ["--spec-type", "ngram-mod,draft-mtp", "--spec-draft-n-max", "2", "--spec-ngram-mod-n-match", "64", *KN[2:], "--spec-draft-sampling", "probabilistic"]; del ARMS["both"]; ARMS.pop("mtp"); ARMS["noext"] = ARMS["join"]
JE = dict(LLAMA_MTP_KV_WINDOW="8192", LLAMA_MTP_PROMPT_TAIL="512", LLAMA_MTP_KV_WINDOW_FIRST="64", LLAMA_SPEC_LONG_ROWS="128", LLAMA_SPEC_EXTEND="16", LLAMA_SHARE_COMPUTE_BUFFERS="1", LLAMA_LOGITS_ONCE="1")
def chat(p, n, temp, seed, eos): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18091/v1/chat/completions", json.dumps(dict(messages=[dict(role="user", content=p)], max_tokens=n, temperature=temp, seed=seed, ignore_eos=eos, cache_prompt=False)).encode(), {"Content-Type": "application/json"}), timeout=1200).read())
bad = 0; RES = {}; SIM = {}; MEM = {}
ENVS = {"rocm-gfx1151": dict(GGML_CUDA_INPUT_BATCH="1", GGML_CUDA_POOL_CROSS_FLUSH="1"), "vulkan": {}}
for where, m0 in [(b, m_) for b in BK for m_ in ("q2b_q4", "q08b_q4")]:
    SRV = BK[where]; L = os.path.dirname(SRV) + ":" + os.environ.get("LD_LIBRARY_PATH", ""); m = where + " " + m0; env = ENVS[where]; r, g = HF[m0]; path = get(r, g)
    a = ["-m", path, *"--parallel 4 --flash-attn on --no-context-shift -c 65536 -ngl -1 --fit off --metrics --kv-unified --threads 8 --jinja --verbosity 4 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic --reasoning off --load-mode none".split()]
    a[a.index("--threads") + 1] = str(min(4, os.cpu_count())); a[a.index("--parallel") + 1] = "4"; a += [] if "--kv-unified" in a else ["--kv-unified"]
    i = a.index("--spec-type"); j = a.index("probabilistic", i); a[i:j + 1] = ["@SPEC"]; env = dict(env)
    for N, arm in enumerate(["ngram", "join", "noext", "noext", "join", "ngram"]):
        x = [z for t in a for z in (ARMS[arm] if t == "@SPEC" else [t])]; lp = f"{R}/c_{m}_{arm}_{N}.log"; log = open(lp, "w"); p = subprocess.Popen([SRV, *x, "--port", "18091"], env=dict(os.environ, LD_LIBRARY_PATH=L, **env, **(dict(JE, LLAMA_SPEC_LONG_ROWS="192", LLAMA_SPEC_EXTEND="0") if arm == "noext" else JE if arm == "join" else {})), stdout=log, stderr=log); ok = False; t0 = time.time()
        while time.time() - t0 < 300 and p.poll() is None and not ok:
            try: ok = urllib.request.urlopen("http://127.0.0.1:18091/health", timeout=3).status == 200
            except Exception: time.sleep(0.5)
        try:
            assert ok, "not ready"; chat("Say hello.", 16, 0, 1, True); line = []
            G8 = (0, 2, 4, 6, 8, 10, 12, 14) if N < 3 else (1, 3, 5, 7, 9, 11, 13, 8)
            def add(k, n_, ms, sim=1): RES.setdefault((m, k, arm), []).append((n_, ms, sim))
            for i in G8:
                kind, q, want, n = PIECES[i]; d = chat(q, n, 0.7, 10 * (N // 3) + i, False); tm = d["timings"]; sim = difflib.SequenceMatcher(None, want.split(), (d["choices"][0]["message"].get("content") or "").split(), autojunk=False).ratio(); add("copy " + kind, tm["predicted_n"], tm["predicted_ms"], sim); line.append("%s%d %.0f" % (kind[0], i, tm["predicted_per_second"]))
            rest = [i for i in range(16) if i not in G8]
            for G in (rest[:2] + rest[4:6], rest[2:4] + rest[6:8]):
                out = [None] * 4
                def go(i): kind, q, want, n = PIECES[G[i]]; out[i] = chat(q, n, 0.7, 10 * (N // 3) + G[i], False)
                th = [threading.Thread(target=go, args=(i,)) for i in range(4)]; t0 = time.time(); [y.start() for y in th]; [y.join() for y in th]; w_ = time.time() - t0; add("4 chats copy new", sum(o["usage"]["completion_tokens"] for o in out), 1000 * w_)
            for i, (kind, q) in enumerate(WRITE): tm = chat(q, 200, 0.7, 10 * (N // 3) + 1, True)["timings"]; add("write " + kind, tm["predicted_n"], tm["predicted_ms"]); add("write all", tm["predicted_n"], tm["predicted_ms"]); line.append("%s %.0f" % (kind, tm["predicted_per_second"]))
            for s_ in (1, 2):
                out = [None] * 4
                def go2(i): out[i] = chat(WRITE[(i + s_) % 6][1], 300, 0.7, 10 * (N // 3) + s_, True)
                th = [threading.Thread(target=go2, args=(i,)) for i in range(4)]; t0 = time.time(); [y.start() for y in th]; [y.join() for y in th]; add("4 chats write", 1200, 1000 * (time.time() - t0))
            for size, w, z in (("8K", 7900, 1), ("8K", 7900, 2), ("32K", 31500, 4)): f_ = first("Read this list. " + text(z, w)); add("prompt " + size, f_[1], 1000 * f_[1] / f_[2]); line.append("p%s %.0f" % (size, f_[2]))
            MEM.setdefault((m, arm), []).append(free()); print("B1252 run", N, m, arm, "; ".join(line), "free", MEM[(m, arm)][-1], flush=True)
        except Exception as e: bad += 1; print("B1252 ERR", m, arm, repr(e)[:300], open(lp, errors="replace").read()[-1500:], flush=True)
        p.kill(); p.wait(); time.sleep(2)
        if N in (0, 1): print("DEVICE", m, re.findall(r"(?:ROCm|Vulkan)0 +model buffer size *= *[\d.]+", open(lp, errors="replace").read())[:1], flush=True); print(sh(f"grep -iE 'LLAMA_MTP_|LONG_ROWS|SPEC_EXTEND|reads the first' {lp} | head -8 | cut -c1-260"), flush=True)
    for t in dict.fromkeys(k[1] for k in RES if k[0] == m):
        out = []; sp = lambda q: 1000 * sum(z[0] for z in q) / max(1, sum(z[1] for z in q)); b = RES.get((m, t, "ngram"), []); bs = sp(b)
        for arm in ARMS:
            q = RES.get((m, t, arm), []); each = [z[0] / z[1] * 1000 for z in q]; pair = sorted((x[0] / x[1]) / (y[0] / y[1]) for x, y in zip(q, b)) or [0]
            out.append("%s all tokens / all time %.0f = %.3fx, reply by reply %.2fx (%.2f to %.2f), lowest %.0f, like the wanted text %.2f" % (arm, sp(q), sp(q) / (bs or 1), st.median(pair), pair[0], pair[-1], min(each or [0]), st.median([z[2] for z in q] or [0])))
        print("B1252 RESULT", m, t, "|", " | ".join(out), flush=True)
    print("B1252 FREE", m, {arm: MEM.get((m, arm)) for arm in ARMS}, flush=True)
print("B1252 DONE", bad, flush=True); os._exit(bool(bad))
