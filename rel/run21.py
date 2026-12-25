#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run21.py BIN MODELS CELL ROUNDS | judge DIR : does an Inkling 2 plan with the picture model on the CPU keep enough video memory at its full context?
Launch lines and environment are Studio's own (plans21.json); the card is held to the free memory of the plan by ballast.py.
A Inkling-2-Mini UD-Q4_K_XL, 19,841 MiB free, 93,184 tokens, picture model on the CPU (the plan of the follow-up of unsloth#25769)
B UD-Q3_K_XL, 16,000 MiB, 84,736 tokens, picture model on the CPU
C UD-IQ2_XXS, 12,212 MiB, 93,184 tokens, picture model on the card (the same 128 MiB reserve, plus the picture part's own buffers)
P today's plan for A: 47,872 tokens, picture model on the card. Pictures only, for the time of a picture.
Each start: a prompt that fills 95% or more of the context, 4 chats at once, one picture (these three were asked for), then 4 chats at once that fill 95% together, then two more pictures. Other questions and other text in every start.
LIMITS, written before the first run (o2 r21, 2026-12-24 04:12 PST):
  lowest free video memory over the whole start >= 256 MiB; no failed allocation, no failed request; no memory in system RAM beyond the plan: GTT at most 64 MiB over its value at the end of the load, and after the load at most the ROCm_Host buffers of the log + 256 MiB of staging memory.
  A and B hold: the reserve of #25769 stays 128 MiB. A or B below 256 MiB: the reserve becomes 256 MiB. C is reported, it decides nothing alone.
  VOID: context, slots or place of the picture model differ from the plan; the fill has under 95% of the context or was read from a cache; the card was not at the plan's free memory (+-8 MiB) at the start or the ballast ended early; fewer than 5 samples per second or a gap over 0.5 s.
Forecast: A lowest free 10 to 150 MiB, B 20 to 180 MiB (one logged load at 11,264 tokens took 67 to 140 MiB more than its plan on one card and 133 MiB less on the other)."""
import base64, concurrent.futures as cf, glob, json, os, re, statistics as st, subprocess, sys, threading, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); PORT = 18121; OUT = os.environ.get("LEAN_OUT", "out/run"); A = json.load(open(H + "/plans21.json"))
CARD = os.environ.get("CARD_DIR"); CUR = None; SRV = 0
for d in glob.glob("/sys/class/drm/card*/device"):
    try:
        if int(open(d + "/mem_info_vram_total").read()) > 20 << 30: CARD = d
    except OSError: pass
rd = lambda k: int(open(CARD + "/mem_info_" + k).read())
def log(*a): print(time.strftime("[%H:%M:%S]"), *a, flush=True)
def post(p, b, t=1800):
    q = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(q, timeout=t))
def ask(msgs, n, eos=False):
    w = time.time(); d = post("/v1/chat/completions", {"messages": msgs, "max_tokens": n, "temperature": 0, "seed": 1, "ignore_eos": not eos}); c = d["choices"][0]; t = d["timings"]
    return {"n": t["prompt_n"], "cached": t.get("cache_n", 0), "out": t.get("predicted_n"), "pp_ms": round(t["prompt_ms"]), "dec": round(t.get("predicted_per_second") or 0, 1), "wall": round(time.time() - w, 2), "text": (c["message"].get("reasoning_content") or "") + "\n" + (c["message"].get("content") or "")}
class Watch(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.ph = "load"; s.d = {}; s.stop = threading.Event(); s.t = time.time(); s.n = 0; s.gap = 0.0; s.tr = []
    def run(s):
        tot = rd("vram_total"); last = time.time()
        while not s.stop.wait(0.05):
            try: f, g, now = (tot - rd("vram_used")) >> 20, rd("gtt_used") >> 20, time.time()
            except (OSError, ValueError): continue
            s.gap = max(s.gap, now - last); last = now; s.n += 1
            x = s.d.setdefault(s.ph, [f, g, g, 0]); x[0] = min(x[0], f); x[1] = max(x[1], g); x[2] = g; x[3] += 1
            if not s.tr or s.tr[-1][1] != f or s.tr[-1][2] != g: s.tr.append([round(now - s.t, 2), f, g, s.ph])
def session(BIN, MD, cell, r):
    f = "%s/%s_r%d.json" % (OUT, cell, r); lf = "%s/srv_%s_r%d.log" % (OUT, cell, r)
    if os.path.exists(f): return
    p = A[cell]; argv = [a.replace("@KIT@", H).replace("@MD@", MD) for a in p["argv"]]; ctx = p["ctx"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "HF_", "BALLAST"))}; env.update(p["env"]); env["LD_LIBRARY_PATH"] = BIN
    for a in argv: # the files come from the page cache, as in Studio's second start
        if a.endswith(".gguf"):
            with open(a, "rb", 0) as h:
                while h.read(1 << 24): pass
    T = json.load(open(H + "/prompts.json"))["rounds"]; I = json.load(open(H + "/images.json")); X = {"cell": cell, "round": r, "plan": {k: p[k] for k in ("free", "ctx", "mm_cpu", "card", "tree")}, "err": "", "req": {}}
    X["free0"] = (rd("vram_total") - rd("vram_used")) >> 20; X["gtt0"] = rd("gtt_used") >> 20; W = Watch(); globals()["CUR"] = W; W.start()
    pieces = [t[k] for t in T for k in ("pp8k", "d16k")]; k0 = (3 * r + ord(cell[0])) % len(pieces); pieces = pieces[k0:] + pieces[:k0]; long = "\n\n".join("Section %d%s%d.\n%s" % (r, cell, i, x[97 * r:]) for i, x in enumerate(pieces * 5))
    U = lambda s: [{"role": "user", "content": s}]
    def cut(n, off): # n tokens of the text from token off on
        return post("/detokenize", {"tokens": TK[off:off + n]})["content"]
    def pic(i): j = (3 * (r - 1) + i) % 6; b = base64.b64encode(open(H + "/img%d.jpg" % j, "rb").read()).decode(); v = ask([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}}, {"type": "text", "text": ["Which number is written in this picture, and which shape and colour do you see?", "Read the number in the white box and name the large coloured shape.", "What is drawn here? Give the shape, its colour and the number."][i % 3] + " (%s%d)" % (cell, r)}]}], 400, True); v["number_ok"] = I["num"][j] in v["text"]; v["want"] = I["num"][j]; return v
    with open(lf, "w") as h:
        P = subprocess.Popen([BIN + "/llama-server", *argv, "--host", "127.0.0.1", "--port", str(PORT)], stdout=h, stderr=subprocess.STDOUT, env=env); globals()["SRV"] = P.pid
        try:
            for _ in range(1200):
                if P.poll() is not None: raise RuntimeError("server ended, rc %s" % P.returncode)
                try:
                    if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2))["status"] == "ok": break
                except Exception: time.sleep(0.5)
            else: raise RuntimeError("no start")
            time.sleep(2); X["free_loaded"] = (rd("vram_total") - rd("vram_used")) >> 20; X["gtt_loaded"] = rd("gtt_used") >> 20; TK = post("/tokenize", {"content": long})["tokens"]
            if cell != "P":
                W.ph = "fill"; X["req"]["fill"] = [ask(U("Start %d of case %s. Read this text.\n\n" % (r, cell) + cut(int(0.962 * ctx), 0) + "\n\nWhat are the three main subjects of the text?"), 200)]; log(cell, r, "fill", {k: X["req"]["fill"][0][k] for k in ("n", "cached", "pp_ms", "dec")}, W.d)
                W.ph = "4 chats"
                with cf.ThreadPoolExecutor(4) as ex: X["req"]["4 chats"] = list(ex.map(lambda i: ask(U("Chat %d of start %d.\n\n" % (i, r) + cut(700 + 400 * i, 5000 * (i + 1) + 777 * r) + "\n\n" + ["Explain this to a pupil.", "Write a short summary.", "Continue the text.", "List what is wrong here."][i]), 400), range(4)))
            W.ph = "picture"; X["req"]["picture"] = [pic(0)]
            if cell != "P":
                W.ph = "4 long chats"; n = int(0.238 * ctx)
                with cf.ThreadPoolExecutor(4) as ex: X["req"]["4 long chats"] = list(ex.map(lambda i: ask(U("Long chat %d of start %d.\n\n" % (i, r) + cut(n, i * n // 2 + 333 * r) + "\n\nWrite about the text."), 200), range(4)))
            W.ph = "2 pictures"; X["req"]["2 pictures"] = [pic(1), pic(2)]; time.sleep(1)
            if cell != "P": # rule of 12-24 06:43: about 60 ordinary prompts of 3,000 to 9,000 tokens, then repeated texts, lowest free memory at the END
                W.ph = "60 prompts"; X["req"]["60 prompts"] = [ask(U("Paper %d of start %d.\n\n" % (i, r) + cut(3000 + (1709 * i) % 5900, (5231 * i + 911 * r) % (len(TK) - 9000)) + "\n\nWhat is it about?"), 24) for i in range(60)]
            if cell != "P": # added 05:20 PST after the runs on pod 10003: guessed text (n-gram drafts of up to 64 tokens) needs buffers for many output rows, one draft of 25 tokens took 42 MiB there
                rep = lambda i, n: ask(U("Repeat the following text word for word, without any comment.\n\n" + cut(n, 9000 * i + 555 * r)), 1500, True)
                W.ph = "repeat"; X["req"]["repeat"] = [rep(1, 900)]; W.ph = "4 repeats"
                with cf.ThreadPoolExecutor(4) as ex: X["req"]["4 repeats"] = list(ex.map(lambda i: rep(i, 900), range(2, 6)))
                time.sleep(1)
            X["rss_hwm"] = int(re.search(r"VmHWM:\s+(\d+)", open("/proc/%d/status" % P.pid).read())[1]) >> 10
        except Exception as z: X["err"] = repr(z)[:300]
        finally:
            W.ph = "end"; P.terminate()
            try: P.wait(60)
            except Exception: P.kill()
            W.stop.set(); globals()["CUR"] = None; globals()["SRV"] = 0
    G = open(lf, errors="replace").read(); el = time.time() - W.t; X.update(phases=W.d, samples_per_s=round(W.n / el, 1), gap=round(W.gap, 3), low=min(v[0] for k, v in W.d.items() if k != "end"), trace=W.tr[:4000])
    X["n_ctx"] = [int(x) for x in re.findall(r"llama_context: n_ctx\s*= (\d+)", G)[:2]]; X["n_seq"] = [int(x) for x in re.findall(r"llama_context: n_seq_max\s*= (\d+)", G)[:1]]; X["buffers"] = sorted(set(re.sub(r"\s+", " ", x) for x in re.findall(r"((?:Vulkan0|Vulkan_Host|CPU[A-Za-z_]*)\s+(?:model|KV|RS|compute|output)\s+buffer size\s*=\s*[\d.]+ MiB)", G)))
    X["clip"] = re.findall(r"[^\n]*(?:mtmd_backends: using|mtmd_context: )[^\n]*", G)[:4]; X["encode_ms"] = [int(x) for x in re.findall(r"(?:image|slice)[^\n]*?encoded in (\d+) ms", G)]; X["seen_free"] = re.findall(r"Vulkan0\s*: [^\n]*?(\d+) MiB free", G)[:1]
    X["drafts"] = [(int(a), int(b)) for a, b in re.findall(r"draft acceptance = [\d.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)", G)]
    X["bad"] = re.findall(r"[^\n]*(?:out of memory|failed to alloc|unable to alloc|allocation fail|growth failed|failed to find a memory slot|GGML_ASSERT|hipErrorOut)[^\n]*", G)[:5]; json.dump(X, open(f, "w"), indent=1)
    log(cell, r, "low", X["low"], "free0", X["free0"], "loaded", X.get("free_loaded"), "gtt", X["gtt0"], X.get("gtt_loaded"), {k: v[:2] for k, v in W.d.items()}, "enc", X["encode_ms"], X["err"], X["bad"][:1])
def judge(d):
    V = {}
    for f in sorted(glob.glob(d + "/*_r?.json")):
        x = json.load(open(f)); c = x["cell"]; p = x["plan"]; v, b = [], []
        if x["err"]: b.append(x["err"])
        if x["bad"]: b.append(x["bad"][0][:160])
        if abs(x["free0"] - p["free"]) > 8: v.append("free at the start %d, plan %d" % (x["free0"], p["free"]))
        if not x["n_ctx"] or abs(x["n_ctx"][0] - p["ctx"]) > 256 or x["n_seq"][:1] != [4]: v.append("context %s slots %s" % (x["n_ctx"], x["n_seq"]))
        if x["samples_per_s"] < 5 or x["gap"] > 0.5: v.append("sampling %.1f/s, gap %.2f s" % (x["samples_per_s"], x["gap"]))
        miss = [k for k in x["req"] if (x["phases"].get(k) or [0, 0, 0, 0])[3] < 5]
        if miss: v.append("no samples in %s" % miss)
        on_cpu = any("using CPU backend" in y for y in x["clip"]); on_card = any(re.search(r"using ROCm\d* backend", y) for y in x["clip"])
        if on_cpu != p["mm_cpu"] or on_card == p["mm_cpu"]: v.append("picture model: %s" % x["clip"][:2])
        for q in x["req"].get("fill", []):
            if q["cached"] > 64 or q["n"] + q["out"] < 0.95 * p["ctx"]: v.append("fill %d tokens, %d cached" % (q["n"], q["cached"]))
        gmax = max((y[1] for k, y in x["phases"].items() if k not in ("load", "end")), default=0); host = sum({re.sub(r"= .*", "", y): float(re.search(r"([\d.]+) MiB", y)[1]) for y in x["buffers"] if y.startswith("ROCm_Host")}.values())
        gl = x.get("gtt_loaded", 0)
        if gmax - gl > 64: b.append("system RAM grew by %d MiB while running" % (gmax - gl))
        if gl - x["gtt0"] > host + 256: b.append("system RAM after the load %d MiB, host buffers %d" % (gl - x["gtt0"], host))
        if c != "P" and x["low"] < 256: b.append("lowest free %d MiB" % x["low"])
        V["%s start %d" % (c, x["round"])] = dict(verdict="VOID" if v else "BELOW" if b else "HOLDS", low=x["low"], low_by_part={k: y[0] for k, y in x["phases"].items() if k != "end"}, took=x["free0"] - x["low"], loaded=x.get("free_loaded"), gtt=[x["gtt0"], gl, gmax], fill=[(q["n"], q["pp_ms"], q["dec"]) for q in x["req"].get("fill", [])], picture_s=[q["wall"] for k in ("picture", "2 pictures") for q in x["req"].get(k, [])], encode_ms=x["encode_ms"], drafts=x.get("drafts"), numbers=[q["number_ok"] for k in ("picture", "2 pictures") for q in x["req"].get(k, [])], void=v, below=b)
    json.dump(V, open(d + "/VERDICT21.json", "w"), indent=1)
    for k, x in V.items(): print("VERDICT", k, json.dumps(x))
if __name__ == "__main__":
    if sys.argv[1] == "judge": judge(sys.argv[2]); sys.exit(0)
    os.makedirs(OUT, exist_ok=True)
    for r in range(1, int(sys.argv[4]) + 1): session(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3], r)
    judge(OUT)
