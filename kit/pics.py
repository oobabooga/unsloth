"""pics.py NAME BIN MODEL MMPROJ OUT [server arguments]: does a llama-server read every picture? ONE file, plain Python 3, any system. Joined 12-25 from the two versions of a1120440cbb8c4714 and a39669639ed4bed0b.
For CUDA on Linux LD_LIBRARY_PATH must hold the CUDA 13 runtime. Environment: PARTS=seq,slots,strict,shapes (default all), PICS_ENV="A=1 B=2" (for the server), PIC_PORT, STRICT_OLD, CONTROL=0 (shapes without the run with the check off).
seq     four pictures of the same size, one after the other in one server with a text chat in between, the first one again; against each one alone in a fresh server. The fault of b13683-mix-ca6b126: only the first is right.
slots   the same pictures while a long text is written in the other slot. Since 12-25 (o1 r249) with two questions that have ONE clear answer (shape, colour): "answer in one short sentence" leaves Qwen4 undecided between "The", "red" and "it", and its first word then moves by up to 0.9
        when only the last bits differ (alone, other micro-batch: 0.85 on an RTX 5090, 0.67 on a CPU). A wrong picture still moves a clear answer by about 1. Every reference question has a fresh server of its own. The clear questions are judged by words ("Square" and "square" are one word; main, 12-25 19:20, calibrated on 4a00bd3 before any number of the new set); the value by tokens is printed beside it (SLOTS_BY=token judges by it).
strict  picture and neighbour in ONE request, so all batches are the same each time; two neighbours with as many tokens and other words. RULES (main, 12-25 18:48 and 18:55, before any run with a real model):
        CUDA: every pair equal to the last bit, one unequal pair stops the release (RTX 5090, 4a00bd3: 90 of 90). Vulkan, ROCm, Metal: 4a00bd3 runs in the same job first; unequal pairs in both = not new (an open row), unequal only in the new package = stop.
        STRICT_OLD names the tag or the strict.json of that run. Nowhere may a value move by more than 0.3. Control: the same words twice must be equal, else VOID; no pair from the same slot = VOID too.
        Experts on the processor (--cpu-moe, --n-cpu-moe): there the kernel depends on the rows per expert of all chats, so this part adds GGML_CPU_TILED_MM=0 and --no-repack to its server.
shapes  a portrait and a landscape picture with as many tokens in ONE request, both orders; against the same request with every picture encoded by itself (--mtmd-batch-max-tokens 0). Control: MTMD_BATCH_CHECK_SHAPE=0 (row 757).
large   only when PARTS names it (PARTS=large): one picture of 1500x1500 (2,116 tokens with Qwen; 1920x1080 has 2,040 and does not reach the fault at -ub 2048) on a mixture of experts model (Qwen3.6-35B-A3B, Qwen4) with the expert cache, two times with a text between; the server must live and read it as a server that
        computes the prompt in the usual order (LLAMA_MOE_LAYER_MAJOR=0). Row 759. Give the cache in the server arguments: --n-cpu-moe 99 --moe-cache-mib 4096; it adds -ub 1024 unless -ub is given. VOID without a log line "decode_layer_major: N ubatches ... pieces" (LLAMA_MOE_LAYER_MAJOR_LOG=1), so without proof that the path ran.
RULE (fixed 12-25 07:50 PST, before any run of the hotfix), the same for all parts: WRONG = the answer misses what the reference names, or its probabilities are others: over the tokens that both replies share, plus the first one that
differs, the share of probability that moved (half the sum of |p - q| over the 20 best tokens) is above 0.3 somewhere. Measured on the first token: the fault 0.93 to 0.97, healthy runs at most 0.10 (two slots, T4 and CPU; the largest
log probability of a tail token can differ by 1.4 there, in b13656-mix-4a00bd3 and b13683-mix-ca6b126 alike: another split of the prompt). A picture that the reference itself misreads counts only by the probabilities (NOTE).
Tokens are compared by their number, not their text (the version 6121dde3 did it by text and was wrong at the end of a reply). shapes proves something only if the CONTROL lines differ: Gemma 4 yes, Qwen3.5 no (it places pictures by width and height).
NOISE lines (no verdict): the slots part again with another text beside the pictures.
The card must hold the model: every server log needs a "CUDA0 / Vulkan0 / ROCm0 / MTL0 model buffer size" of more than 100 MiB, else the run is VOID (exit 2). WANT=CUDA (Vulkan, ROCm, MTL) asks for that one, WANT=cpu switches it off.
The last line of a run is "VERDICT PICS NAME ALL PASS" or "... ALL NOT GREEN"; exit 0 / 1 (2 = VOID: server did not start, or no card)."""
import base64, json, math, os, re, socket, struct, subprocess, sys, threading, time, urllib.request, zlib
sys.stdout.reconfigure(encoding="utf-8", errors="replace"); N, D, M, MP, O = sys.argv[1:6]; X = sys.argv[6:]; O = O + "/pics_" + N; os.makedirs(O, exist_ok=True); PORT = 0; W, H = 768, 512
c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
def png(items, bg=(255, 255, 255), W=W, H=H):
    raw = bytearray()
    for y in range(H):
        r = bytearray(bytes(bg) * W)
        for k, cx, cy, s, col in items:
            d = abs(y - cy)
            if d > s: continue
            h = s if k == "square" else int(math.sqrt(s * s - d * d)) if k == "circle" else max(0, (y - (cy - s)) // 2); a, b = max(0, cx - h), min(W, cx + h); r[3 * a:3 * b] = bytes(col) * (b - a)
        raw.append(0); raw += r
    return base64.b64encode(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(bytes(raw), 6)) + c(b"IEND", b"")).decode()
R, G, B, Y, K = (220, 30, 30), (30, 160, 60), (40, 60, 220), (240, 200, 20), (20, 20, 20)
P = [("red circle", png([("circle", 384, 256, 170, R)]), ("red", "circle|round|ball|disc|dot")), ("blue square", png([("square", 384, 256, 150, B)]), ("blue", "square|rectangle|box")),
     ("green triangle", png([("triangle", 384, 256, 190, G)]), ("green", "triang")), ("two yellow circles", png([("circle", 200, 256, 120, Y), ("circle", 568, 256, 120, Y)], K), ("yellow", "circle|round|ball|disc|dot"))]
Q = "Which shape is in this picture, and which colour does it have? Answer in one short sentence."
CLEAR = [("Which shape is in this picture: circle, square or triangle? Answer with one word.", 1), ("Which colour does the shape in this picture have: red, green, blue or yellow? Answer with one word.", 0)]; CQ = [(i, q, w) for i in (0, 1, 2, 3, 0) for q, w in CLEAR]
def http(p, b=None, t=900): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
def word(t): w = (t.get("token") or "").lstrip(" ").lower(); return w if w else "#%d" % t["id"]   # only capital letters and leading spaces are folded (main, 12-25 19:20): "Square", "square" and " square" are one word; a token without text keeps its number
def words(L):
    r = {}
    for t in L: r[word(t)] = r.get(word(t), 0.0) + math.exp(t["logprob"])
    return r
def ask(g, q=None, n=48):
    ps = g if isinstance(g, (list, tuple)) else [g] if g else []; m = [dict(type="image_url", image_url=dict(url="data:image/png;base64," + x)) for x in ps] + [dict(type="text", text=q or (Q if ps else "Name three colours."))]
    j = http("/v1/chat/completions", dict(messages=[dict(role="user", content=m)], max_tokens=n, temperature=0, seed=42, cache_prompt=False, logprobs=True, top_logprobs=20, chat_template_kwargs=dict(enable_thinking=False)))["choices"][0]
    L = j["logprobs"]["content"]; return {"text": ((j["message"].get("reasoning_content") or "") + " " + (j["message"].get("content") or "")).strip(), "tok": [x["id"] for x in L], "end": j.get("finish_reason"), "words": [word(x) for x in L], "wtop": [words(x["top_logprobs"]) for x in L], "top": [{str(t["id"]): t["logprob"] for t in x["top_logprobs"]} for x in L], "twice": sum(len({t["id"] for t in x["top_logprobs"]}) != len(x["top_logprobs"]) for x in L)}   # by number: several special tokens have the same empty text
def free():
    with socket.socket() as x: x.bind(("127.0.0.1", 0)); return x.getsockname()[1]
def server(name, run, more=(), env=""):
    global PORT; PORT = int(os.environ.get("PIC_PORT") or free())   # a fixed port can belong to somebody else's server on a shared machine
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "MTMD_"))}; e.update(x.split("=", 1) for x in (os.environ.get("PICS_ENV", "") + " " + env).split()); e["LD_LIBRARY_PATH"] = D + os.pathsep + e.get("LD_LIBRARY_PATH", ""); lp = "%s/%s.log" % (O, name)
    x = D + "/llama-server" + (".exe" if os.name == "nt" else ""); a = [] if "--parallel" in more else ["--parallel", "1"]
    p = subprocess.Popen([x, "-m", M, "--mmproj", MP, "--jinja", "-c", "8192", *a, "-ngl", "99", "-lv", "4", *X, *more, "--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lp, "wb"), stderr=subprocess.STDOUT, env=e, cwd=D)
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None or time.time() - t0 > 600: print("VERDICT PICS %s ALL VOID: server %s did not start: %s" % (N, name, open(lp, errors="replace").read()[-600:]), flush=True); sys.exit(2)
            try: http("/health", t=3); time.sleep(0.3)
            except Exception: time.sleep(0.5); continue
            if p.poll() is None: break
        r = run()
    finally:
        p.terminate()
        try: p.wait(60)
        except Exception: p.kill(); p.wait()
    want = os.environ.get("WANT", ""); g = [(n, float(m)) for n, m in re.findall(r"(CUDA|Vulkan|ROCm|MTL)\d*(?:_Mapped)? model buffer size\s*=\s*([\d.]+) MiB", open(lp, errors="replace").read())]
    if want.lower() != "cpu" and sum(m for n, m in g if want in ("", n)) <= 100: print("VERDICT PICS %s ALL VOID: server %s did not put the model on the card (%s)" % (N, name, g), flush=True); sys.exit(2)
    return r
right = lambda t, w: all(re.search(x, t.lower().replace("\n", " ")) for x in w); PARTS = os.environ.get("PARTS", "seq,slots,strict,shapes").split(","); ALL = []; short = lambda t, n=90: t[:n].replace("\n", " ")
def tv(p, q): f = lambda d, t: math.exp(d[t]) if t in d else 0.0; return 0.5 * sum(abs(f(p, t) - f(q, t)) for t in set(p) | set(q))
def far(a, b):   # (largest share of probability that moved over the common start of both replies and the first token after it, number of tokens compared)
    n = 0
    while n < min(len(a["tok"]), len(b["tok"])) and a["tok"][n] == b["tok"][n]: n += 1
    k = min(n + 1, len(a["top"]), len(b["top"])); assert k and not a["twice"] and not b["twice"], "no scores, or one token twice in a list"; return max([tv(a["top"][i], b["top"][i]) for i in range(k)] or [1.0]), k
def strict():   # one request with two prompts: picture i and 69 tokens of one of two texts -> per question: largest change between the texts, pairs, pairs equal to the last bit, control pairs (same text), equal control pairs
    mk = http("/props").get("media_marker", "<__media__>"); r = []; T = [http("/tokenize", dict(content=x * 40))["tokens"][:69] for x in ("The keeper of the lighthouse wrote down the weather of every day. ", "Jupiter has many moons, and its red storm is older than any city. ")]
    for i, q, w in CQ[:8]:
        t = http("/apply-template", dict(messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/png;base64," + P[i][1])), dict(type="text", text=q)])], chat_template_kwargs=dict(enable_thinking=False)))["prompt"]; t, c1 = re.subn(r"<__media[^>]*__>", mk, t); assert c1 == 1, "no picture mark in the prompt"; by = {}; v = []
        for k in (0, 0, 1, 1, 0, 1, 0, 1):   # the server gives the picture another slot from request to request, only the same slot is compared; at least four requests, up to eight until one slot has seen both texts and one text twice
            if sum(map(len, sum(by.values(), []))) >= 4 and any(x and y for x, y in by.values()) and any(len(x) > 1 for x in sum(by.values(), [])): break
            j = min(http("/completion", dict(prompt=[dict(prompt_string=t, multimodal_data=[P[i][1]]), T[k]], n_predict=4, temperature=0, seed=42, n_probs=20, cache_prompt=False, ignore_eos=True)), key=lambda x: x.get("index", 0)); by.setdefault(j["id_slot"], [[], []])[k].append([{str(z["id"]): z["logprob"] for z in x["top_logprobs"]} for x in j["completion_probabilities"]])
        for x, y in by.values(): v += [(tv(a[0], b[0]), a == b) for a in x for b in y]
        c = [p == q for x in sum(by.values(), []) for n, p in enumerate(x) for q in x[n + 1:]]; r.append(("%s, %s" % (P[i][0], ("colour", "shape")[w]), max(a for a, _ in v) if v else 9.0, len(v), sum(b for _, b in v), len(c), sum(c)))
    return r
def farw(a, b):   # the same as far(), by words: how much probability went to ANOTHER WORD (Qwen4: "square" 0.60 and "Square" 0.37 alone, 0.30 and 0.67 beside a chat = 0.31 by tokens, 0.00 by words; Mac task 1100, b13656-mix-4a00bd3)
    n = 0
    while n < min(len(a["words"]), len(b["words"])) and a["words"][n] == b["words"][n]: n += 1
    return max([0.5 * sum(abs(a["wtop"][i].get(w, 0) - b["wtop"][i].get(w, 0)) for w in set(a["wtop"][i]) | set(b["wtop"][i])) for i in range(min(n + 1, len(a["wtop"]), len(b["wtop"])))] or [1.0])
BY = os.environ.get("SLOTS_BY", "word"); GOOD = []
def one(part, what, a, b, w, bad, clear=False):   # clear: a question with one clear answer, so a reference that misreads it is a fault too 
    d, k = far(a, b); good = right(a["text"], w); GOOD.append(good); dw = farw(a, b); ok = (dw if clear and BY == "word" else d) <= 0.3 and (right(b["text"], w) or not good) and (good or not clear); print("PICS %s %s, %s: %s, moved %.3f (%d tokens)%s%s | reference: %s | here: %s" % (N, part, what, "ok" if ok else "WRONG", d, k, ", by words %.3f" % dw if clear else "", "" if good else " NOTE: the reference misreads it too", short(a["text"], 150), short(b["text"], 150)), flush=True)
    if not ok: bad.append(what)
def end(part, bad): ALL.append("FAIL: " + ", ".join(bad) if bad else "PASS" if any(GOOD) else "VOID: the reference misreads every picture"); GOOD.clear(); print("VERDICT PICS %s %s %s" % (N, part, ALL[-1]), flush=True)
def slots(ask1="Tell a long story about a lighthouse, part %d."):
    stop = []; seen = []; err = []
    def text():
        try:
            while not stop: seen.append(ask(None, ask1 % (len(seen) + 1), 300)["text"])
        except Exception as x: err.append(repr(x)[:200])
    t = threading.Thread(target=text, daemon=True); t.start(); time.sleep(2); r = [ask(P[i][1], q, m) for i, q, w, m in SQ]; stop.append(1); t.join(300); return r, seen, err
if "seq" in PARTS: ref = [server("fresh_%d" % i, lambda g=g: ask(g)) for i, (n, g, w) in enumerate(P)]
if "seq" in PARTS:
    order = [0, None, 1, 2, 3, 0]; got = server("all", lambda: [ask(P[i][1] if i is not None else None) for i in order]); json.dump([ref, got], open(O + "/seq.json", "w"), indent=1); bad = []
    for k, i in enumerate(order):
        if i is not None: one("seq", "%s (request %d)" % (P[i][0], k + 1), ref[i], got[k], P[i][2], bad)
    end("seq", bad)
if "slots" in PARTS:
    SQ = [(i, q, (P[i][2][w],), 8) for i, q, w in CQ]; first = server("fresh_clear_0", lambda: ask(P[0][1], CQ[0][1], 8)); think = first["end"] == "length"   # a model that thinks aloud (Inkling 2) has not answered after 8 tokens: it gets the open question with 48 tokens, as before row 834
    if think: SQ = [(i, None, P[i][2], 48) for i in (0, 1, 2, 3, 0)]; print("NOTE %s slots: this model thinks aloud, so it gets the open question with 48 tokens" % N, flush=True)
    u = 4 if think else 8; refc = ([] if think else [first]) + [server("fresh_clear_%d" % (k + think), lambda i=i, q=q, m=m: ask(P[i][1], q, m)) for k, (i, q, w, m) in enumerate(SQ[:u]) if think or k]; refc += refc[:len(SQ) - u]
    got, seen, err = server("slots", slots, ("--parallel", "2", "--kv-unified")); json.dump([got, seen, err, refc], open(O + "/slots.json", "w"), indent=1); bad = []; what = lambda k: "%s (%d)" % (P[SQ[k][0]][0], k + 1) if think else "%s, %s (%d)" % (P[CQ[k][0]][0], ("colour", "shape")[CQ[k][2]], k // 2 + 1)
    for k, (i, q, w, m) in enumerate(SQ): one("slots", what(k), refc[k], got[k], w, bad, True)
    odd = [t for t in seen if len(t.split()) > 60 and len(set(t.lower().split())) < 0.25 * len(t.split())]; print("PICS %s slots: %d texts ran beside the pictures, %d repeat themselves, errors %s | %s" % (N, len(seen), len(odd), err, short(seen[0] if seen else "")))
    if err or odd or not seen: bad.append("the text beside the pictures")
    if os.environ.get("CONTROL", "1") != "0":
        x = server("slots_other", lambda: slots("List many facts about the planet Jupiter, part %d."), ("--parallel", "2", "--kv-unified"))[0]
        for k in range(len(SQ)): print("NOISE %s slots, %s: other text beside it: moved %.3f against the reference, %.3f against the first text | %s" % (N, what(k), far(refc[k], x[k])[0], far(got[k], x[k])[0], short(x[k]["text"])))
    end("slots", bad)
if "strict" in PARTS:
    moe = any(x in ("--cpu-moe", "--n-cpu-moe", "-ncmoe", "-cmoe") for x in X); res = server("strict", strict, ("--parallel", "2", "--kv-unified", *(["--no-repack"] if moe else [])), "GGML_CPU_TILED_MM=0" if moe else ""); json.dump(res, open(O + "/strict.json", "w"), indent=1); bad = []
    back = ([n for n, m in re.findall(r"(CUDA|Vulkan|ROCm|MTL)\d*(?:_Mapped)? model buffer size\s*=\s*([\d.]+) MiB", open(O + "/strict.log", errors="replace").read()) if float(m) > 100] or ["cpu"])[0]; so = os.environ.get("STRICT_OLD", ""); so = so if so.endswith(".json") or not so else "%s/pics_%s_%s/strict.json" % (os.path.dirname(O), N.split("_")[0], so); old = json.load(open(so)) if so and os.path.exists(so) and os.path.dirname(os.path.abspath(so)) != os.path.abspath(O) else None
    uneq = sum(p - e for _, _, p, e, _, _ in res); ou = sum(x[2] - x[3] for x in old) if old else 0; void = [n for n, _, p, _, cp, ce in res if not p or not cp or ce < cp] + (["the run of the old package"] if old and any(not x[2] or not x[4] or x[5] < x[4] for x in old) else [])
    for n, d, p, e, cp, ce in res:
        ok = d <= 0.3 and (e == p or back != "CUDA" and ou > 0); GOOD.append(True); print("PICS %s strict, %s: %s, other words beside it: %d of %d pairs equal to the last bit, moved at most %.4f | control, same words: %d of %d equal" % (N, n, "ok" if e == p and ok else "not equal" if ok else "WRONG", e, p, d, ce, cp), flush=True)
        if not ok: bad.append(n)
    print("PICS %s strict: %s, %d of %d pairs unequal%s%s" % (N, back, uneq, sum(x[2] for x in res), ", experts on the processor with GGML_CPU_TILED_MM=0 --no-repack" if moe else "", " | old package: %d of %d unequal" % (ou, sum(x[2] for x in old)) if old else ""), flush=True)
    if void: GOOD.clear(); ALL.append("VOID: control not equal or no pair: " + ", ".join(void)); print("VERDICT PICS %s strict %s" % (N, ALL[-1]), flush=True)
    elif bad and back != "CUDA" and not old and max(x[1] for x in res) <= 0.3: GOOD.clear(); ALL.append("OPEN: unequal pairs on %s, needs 4a00bd3 in the same job (STRICT_OLD)" % back); print("VERDICT PICS %s strict %s" % (N, ALL[-1]), flush=True)
    else: end("strict", bad); uneq and not bad and print("NOTE %s strict: unequal pairs on %s, not new, the old package has them too: open row" % (N, back), flush=True)
if "shapes" in PARTS:
    F = lambda land: [("circle", 160, 240, 90, R), ("square", 480, 240, 90, B), ("triangle", 800, 240, 100, G)] if land else [("circle", 240, 160, 90, R), ("square", 240, 480, 90, B), ("triangle", 240, 800, 100, G)]
    land, port = png(F(True), W=960, H=480), png(F(False), W=480, H=960); ask2 = "Look at the SECOND picture only. List its three shapes from %s, each with its colour."
    todo = [("landscape, then portrait", [land, port], ask2 % "top to bottom"), ("portrait, then landscape", [port, land], ask2 % "left to right")]; run = lambda: [ask(ps, q, 60) for _, ps, q in todo]; bad = []
    a = server("shapes_single", run, ("--mtmd-batch-max-tokens", "0")); b = server("shapes", run); json.dump([a, b], open(O + "/shapes.json", "w"), indent=1)
    for (what, _, _), x, y in zip(todo, a, b): one("shapes", what, x, y, ("red.*blue.*green",), bad)
    if os.environ.get("CONTROL", "1") != "0":
        for (what, _, _), x, y in zip(todo, a, server("shapes_off", run, (), "MTMD_BATCH_CHECK_SHAPE=0")): print("CONTROL %s shapes, %s, check off: moved %.3f | %s" % (N, what, far(x, y)[0], short(y["text"], 150)))
    end("shapes", bad)
if "large" in PARTS:
    big = png([("circle", 270, 750, 200, R), ("square", 750, 750, 180, B), ("triangle", 1220, 750, 220, G)], W=1500, H=1500); ask3 = "List the three shapes in this picture from left to right, each with its colour."; ub = () if "-ub" in X else ("-ub", "1024")
    def run():
        r = []
        for g in (big, None, big):
            try: r.append(ask(g, ask3 if g else None, 60))
            except Exception as x: r.append(repr(x)[:120]); break
        return r
    a = server("large_ref", run, ub, "LLAMA_MOE_LAYER_MAJOR=0"); b = server("large", run, ub, "LLAMA_MOE_LAYER_MAJOR_LOG=1"); json.dump([a, b], open(O + "/large.json", "w"), indent=1); bad = []
    grp = re.findall(r"decode_layer_major: (\d+) ubatches \((\d+) tokens", open(O + "/large.log", errors="replace").read()); print("PICS %s large: %d prompt groups ran %s" % (N, len(grp), grp[:4]), flush=True)
    if any(isinstance(x, str) for x in a) or len(a) < 3: ALL.append("VOID: the reference server stopped"); print("VERDICT PICS %s large %s %s" % (N, ALL[-1], a[-1]), flush=True)
    elif isinstance(b[-1], str): ALL.append("FAIL: the server stopped at request %d (%s)" % (len(b), b[-1])); print("VERDICT PICS %s large %s | %s" % (N, ALL[-1], short(open(O + "/large.log", errors="replace").read()[-400:], 400)), flush=True)
    elif not grp: ALL.append("VOID: no prompt group ran, so the test says nothing"); print("VERDICT PICS %s large %s" % (N, ALL[-1]), flush=True)
    else:
        for k in (0, 2): one("large", "1500x1500 (request %d)" % (k + 1), a[k], b[k], ("red.*blue.*green",), bad)
        end("large", bad)
g = bool(ALL) and all(v == "PASS" for v in ALL); print("VERDICT PICS %s ALL %s" % (N, "PASS" if g else "NOT GREEN: " + " | ".join(v[:80] for v in ALL)), flush=True); sys.exit(0 if g else 1)
