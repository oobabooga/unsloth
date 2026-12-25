"""pics.py NAME BIN MODEL MMPROJ OUT [server arguments]: does a server read every picture, not only the first one after its start? Four pictures of the same size with the same question:
each one alone in a fresh server (the reference), then all of them in one server with a text chat in between, and the first one again. PASS: every answer names what is in the picture, and the
probabilities of the first token are those of the fresh server (largest difference of the 20 best log probabilities at most 0.5). The fault of b13683-mix-ca6b126: only the first picture is right.
Two more parts: SLOTS = two slots, a long text in one while the four pictures go through the other. SHAPES = a portrait and a landscape picture in one request, both orders, against the same
request with every picture encoded by itself (--mtmd-batch-max-tokens 0). PARTS=seq,slots,shapes chooses."""
import base64, json, math, os, re, struct, subprocess, sys, threading, time, urllib.request, zlib
N, D, M, MP, O = sys.argv[1:6]; X = sys.argv[6:]; O = O + "/pics_" + N; os.makedirs(O, exist_ok=True); PORT = int(os.environ.get("PIC_PORT", "18979")); W, H = 768, 512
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
    gs = g if isinstance(g, list) else [g] if g else []; m = [dict(type="text", text=q or (Q if g else "Name three colours."))]; m = [dict(type="image_url", image_url=dict(url="data:image/png;base64," + x)) for x in gs] + m
    j = http("/v1/chat/completions", dict(messages=[dict(role="user", content=m)], max_tokens=n, temperature=0, seed=42, cache_prompt=False, logprobs=True, top_logprobs=20, chat_template_kwargs=dict(enable_thinking=False)))["choices"][0]
    L = j["logprobs"]["content"]; return {"text": ((j["message"].get("reasoning_content") or "") + " " + (j["message"].get("content") or "")).strip(), "first": {t["token"]: t["logprob"] for t in L[0]["top_logprobs"]}}
def server(name, todo, np=1, more=(), run=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}; e["LD_LIBRARY_PATH"] = D + ":" + e.get("LD_LIBRARY_PATH", ""); lp = "%s/%s.log" % (O, name)
    p = subprocess.Popen([D + "/llama-server", "-m", M, "--mmproj", MP, "--jinja", "-c", "8192", "--parallel", str(np), "-ngl", "99", *X, *more, "--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lp, "w"), stderr=subprocess.STDOUT, env=e, cwd=D)
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None or time.time() - t0 > 600: raise SystemExit("VERDICT PICS %s VOID: server %s did not start: %s" % (N, name, open(lp, errors="replace").read()[-600:]))
            try: http("/health", t=3); break
            except Exception: time.sleep(0.5)
        return run() if run else [ask(g) for g in todo]
    finally:
        p.terminate()
        try: p.wait(60)
        except Exception: p.kill(); p.wait()
PARTS = os.environ.get("PARTS", "seq,slots,shapes").split(","); right = lambda t, w: all(re.search(x, t.lower()) for x in w); ALL = []
def far(a, b): q = [t for t in a["first"] if t in b["first"]]; return max([abs(a["first"][t] - b["first"][t]) for t in q] or [99])
def end(part, bad, void): v = "VOID, the reference already misreads: %s" % void if void else "PASS" if not bad else "FAIL: " + ", ".join(bad); ALL.append(v); print("VERDICT PICS %s %s %s" % (N, part, v), flush=True)
ref = {n: server("fresh_%d" % i, [g])[0] for i, (n, g, w) in enumerate(P)} if {"seq", "slots"} & set(PARTS) else {}
def judge(part, order, got):
    bad = []; void = []
    for k, i in enumerate(order):
        if i is None: continue
        n, g, w = P[i]; a, b = ref[n], got[k]; d = far(a, b); ok = right(b["text"], w) and d <= 0.5
        if not right(a["text"], w): void.append(n)
        if not ok: bad.append("%s (request %d)" % (n, k + 1))
        print("PICS %s %s request %d, %s: %s, difference %.3f | fresh: %s | here: %s" % (N, part, k + 1, n, "ok" if ok else "WRONG", d, a["text"][:90].replace("\n", " "), b["text"][:90].replace("\n", " ")))
    end(part, bad, void)
if "seq" in PARTS: order = [0, None, 1, 2, 3, 0]; got = server("all", [P[i][1] if i is not None else None for i in order]); json.dump([ref, got], open(O + "/pics.json", "w"), indent=1); judge("seq", order, got)
if "slots" in PARTS:
    def both():
        stop = []; seen = []
        def text():
            while not stop: seen.append(ask(None, "Write a long story about a lighthouse keeper and the sea.", 400)["text"])
        t = threading.Thread(target=text); t.start(); time.sleep(1.5); out = []
        try: out = [ask(P[i][1]) for i in (0, 1, 2, 3, 0)]
        finally: stop.append(1); t.join()
        out.append(seen); return out
    got = server("slots", None, 2, (), both); seen = got.pop(); json.dump([got, seen], open(O + "/slots.json", "w"), indent=1); judge("slots", [0, 1, 2, 3, 0], got)
    odd = [t for t in seen if len(t) > 400 and len(set(t.split())) < 0.25 * len(t.split())]; print("PICS %s slots: %d long texts beside the pictures, %d of them repeat themselves | %s" % (N, len(seen), len(odd), seen[0][:120].replace("\n", " ")))
    if odd or not seen: end("slots text", ["text beside the pictures"], [])
if "shapes" in PARTS:
    tall = png([("circle", 256, 160, 120, R), ("square", 256, 600, 100, B)], W=512, H=768); wide = png([("triangle", 180, 256, 130, G), ("circle", 580, 256, 120, Y)], K, W=768, H=512)
    q2 = "There are two pictures. Name the shapes and colours of the first picture, then those of the second picture. Two short sentences."; todo = [[tall, wide], [wide, tall]]; run = lambda: [ask(g, q2, 90) for g in todo]
    one = server("shapes_one", None, 1, ("--mtmd-batch-max-tokens", "0"), run); two = server("shapes", None, 1, (), run); json.dump([one, two], open(O + "/shapes.json", "w"), indent=1); bad = []; void = []; w = ("red", "blue", "green", "yellow")
    for k, name in enumerate(("portrait + landscape", "landscape + portrait")):
        d = far(one[k], two[k]); ok = right(two[k]["text"], w) and d <= 0.5
        if not right(one[k]["text"], w): void.append(name)
        if not ok: bad.append(name)
        print("PICS %s shapes %s: %s, difference %.3f | each alone: %s | together: %s" % (N, name, "ok" if ok else "WRONG", d, one[k]["text"][:200].replace("\n", " "), two[k]["text"][:200].replace("\n", " ")))
    end("shapes", bad, void)
print("VERDICT PICS %s ALL %s" % (N, "PASS" if ALL and all(v == "PASS" for v in ALL) else "NOT GREEN: " + " | ".join(v[:60] for v in ALL)), flush=True)
