"""pics.py NAME BIN MODEL MMPROJ OUT [server arguments]: does a llama-server read every picture? ONE file, plain Python 3, any system.
For CUDA on Linux LD_LIBRARY_PATH must hold the CUDA 13 runtime. Environment: PARTS=seq,slots,shapes (default all), PICS_ENV="A=1 B=2" (for the server), PIC_PORT, CONTROL=0 (shapes without the run with the check off).
seq     four pictures of the same size, one after the other in one server with a text chat in between, the first one again; against each one alone in a fresh server. The fault of b13683-mix-ca6b126: only the first is right.
slots   the same pictures while a long text is written in the other slot.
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
def http(p, b=None, t=900): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
def ask(g, q=None, n=48):
    ps = g if isinstance(g, (list, tuple)) else [g] if g else []; m = [dict(type="image_url", image_url=dict(url="data:image/png;base64," + x)) for x in ps] + [dict(type="text", text=q or (Q if ps else "Name three colours."))]
    j = http("/v1/chat/completions", dict(messages=[dict(role="user", content=m)], max_tokens=n, temperature=0, seed=42, cache_prompt=False, logprobs=True, top_logprobs=20, chat_template_kwargs=dict(enable_thinking=False)))["choices"][0]
    L = j["logprobs"]["content"]; return {"text": ((j["message"].get("reasoning_content") or "") + " " + (j["message"].get("content") or "")).strip(), "tok": [x["id"] for x in L], "top": [{str(t["id"]): t["logprob"] for t in x["top_logprobs"]} for x in L], "twice": sum(len({t["id"] for t in x["top_logprobs"]}) != len(x["top_logprobs"]) for x in L)}   # by number: several special tokens have the same empty text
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
right = lambda t, w: all(re.search(x, t.lower().replace("\n", " ")) for x in w); PARTS = os.environ.get("PARTS", "seq,slots,shapes").split(","); ALL = []; short = lambda t, n=90: t[:n].replace("\n", " ")
def tv(p, q): f = lambda d, t: math.exp(d[t]) if t in d else 0.0; return 0.5 * sum(abs(f(p, t) - f(q, t)) for t in set(p) | set(q))
def far(a, b):   # (largest share of probability that moved over the common start of both replies and the first token after it, number of tokens compared)
    n = 0
    while n < min(len(a["tok"]), len(b["tok"])) and a["tok"][n] == b["tok"][n]: n += 1
    k = min(n + 1, len(a["top"]), len(b["top"])); assert k and not a["twice"] and not b["twice"], "no scores, or one token twice in a list"; return max([tv(a["top"][i], b["top"][i]) for i in range(k)] or [1.0]), k
GOOD = []
def one(part, what, a, b, w, bad):
    d, k = far(a, b); good = right(a["text"], w); GOOD.append(good); ok = d <= 0.3 and (right(b["text"], w) or not good); print("PICS %s %s, %s: %s, moved %.3f (%d tokens)%s | reference: %s | here: %s" % (N, part, what, "ok" if ok else "WRONG", d, k, "" if good else " NOTE: the reference misreads it too", short(a["text"], 150), short(b["text"], 150)), flush=True)
    if not ok: bad.append(what)
def end(part, bad): ALL.append("FAIL: " + ", ".join(bad) if bad else "PASS" if any(GOOD) else "VOID: the reference misreads every picture"); GOOD.clear(); print("VERDICT PICS %s %s %s" % (N, part, ALL[-1]), flush=True)
def slots(ask1="Tell a long story about a lighthouse, part %d."):
    stop = []; seen = []; err = []
    def text():
        try:
            while not stop: seen.append(ask(None, ask1 % (len(seen) + 1), 300)["text"])
        except Exception as x: err.append(repr(x)[:200])
    t = threading.Thread(target=text, daemon=True); t.start(); time.sleep(2); r = [ask(P[i][1]) for i in (0, 1, 2, 3, 0)]; stop.append(1); t.join(300); return r, seen, err
if {"seq", "slots"} & set(PARTS): ref = [server("fresh_%d" % i, lambda g=g: ask(g)) for i, (n, g, w) in enumerate(P)]
if "seq" in PARTS:
    order = [0, None, 1, 2, 3, 0]; got = server("all", lambda: [ask(P[i][1] if i is not None else None) for i in order]); json.dump([ref, got], open(O + "/seq.json", "w"), indent=1); bad = []
    for k, i in enumerate(order):
        if i is not None: one("seq", "%s (request %d)" % (P[i][0], k + 1), ref[i], got[k], P[i][2], bad)
    end("seq", bad)
if "slots" in PARTS:
    got, seen, err = server("slots", slots, ("--parallel", "2", "--kv-unified")); json.dump([got, seen, err], open(O + "/slots.json", "w"), indent=1); bad = []
    for k, i in enumerate((0, 1, 2, 3, 0)): one("slots", "%s (%d)" % (P[i][0], k + 1), ref[i], got[k], P[i][2], bad)
    odd = [t for t in seen if len(t.split()) > 60 and len(set(t.lower().split())) < 0.25 * len(t.split())]; print("PICS %s slots: %d texts ran beside the pictures, %d repeat themselves, errors %s | %s" % (N, len(seen), len(odd), err, short(seen[0] if seen else "")))
    if err or odd or not seen: bad.append("the text beside the pictures")
    if os.environ.get("CONTROL", "1") != "0":
        x = server("slots_other", lambda: slots("List many facts about the planet Jupiter, part %d."), ("--parallel", "2", "--kv-unified"))[0]
        for k, i in enumerate((0, 1, 2, 3, 0)): print("NOISE %s slots, %s (%d): other text beside it: moved %.3f against the reference, %.3f against the first text | %s" % (N, P[i][0], k + 1, far(ref[i], x[k])[0], far(got[k], x[k])[0], short(x[k]["text"])))
    end("slots", bad)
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
