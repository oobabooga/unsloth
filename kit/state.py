"""state.py NAME BIN MODELDIR OUT KIND: row 1045. Does a llama-server give the same answer to the same picture again, and how far is it from the processor?
Each arm = one fresh server; the same requests in the same order; answers are compared to the last bit (letters: a = first answer, b = second kind ...). KIND = vulkan | rocm."""
import json, math, os, re, socket, subprocess, sys, time, urllib.request
sys.stdout.reconfigure(encoding="utf-8", errors="replace"); N, D, MD, O, KIND = sys.argv[1:6]; os.makedirs(O, exist_ok=True)
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pics.py"), encoding="utf-8").read()
ns = {}; a = s.index("c = lambda t, d"); z = s.index("Q = \"Which shape"); exec("import base64, json, math, os, re, struct, zlib\nW, H = 768, 512\n" + s[a:z], ns); P = ns["P"]
Q = "Which shape is in this picture, and which colour does it have? Answer in one short sentence."
LONG = "The keeper of the lighthouse wrote down the weather of every day, and the harbour office filed each page. " * 20 + "\nWho wrote down the weather? Answer in one short sentence."
MODELS = json.loads(os.environ["MODELS"]) if os.environ["MODELS"].startswith("{") else json.load(open(os.environ["MODELS"])); T0 = time.time(); LIMIT = float(os.environ.get("LIMIT", "8400"))
def free():
    with socket.socket() as x: x.bind(("127.0.0.1", 0)); return x.getsockname()[1]
def run(m, arm, reqs, args=(), env="", gpu=True):
    """reqs: list of (key, picture or None, text) -> list of (key, text, [ {token: logprob} per position ])"""
    if time.time() - T0 > LIMIT: print("SKIPPED (time)", m, arm, flush=True); return None
    f, mm, base = MODELS[m]; port = free(); lp = "%s/%s_%s.log" % (O, m, arm); e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "MTMD_"))}; e.update(x.split("=", 1) for x in env.split()); e["LD_LIBRARY_PATH"] = D
    p = subprocess.Popen([D + "/llama-server" + (".exe" if os.name == "nt" else ""), "-m", MD + "/" + f, "--mmproj", MD + "/" + mm, "--jinja", "-c", "8192", "--parallel", "1", "-lv", "4", *(["-ngl", "99", *base] if gpu else ["-ngl", "0", "--device", "none", "--no-mmproj-offload", "--no-op-offload"]), *args, "--host", "127.0.0.1", "--port", str(port)], stdout=open(lp, "wb"), stderr=subprocess.STDOUT, env=e, cwd=D)
    def http(path, b=None, t=900): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
    r = []
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None or time.time() - t0 > 900: print("ARM %s %s: SERVER DID NOT START: %s" % (m, arm, open(lp, errors="replace").read()[-500:]), flush=True); return None
            try: http("/health", t=3); break
            except Exception: time.sleep(0.5)
        for key, g, q in reqs:
            c = ([dict(type="image_url", image_url=dict(url="data:image/png;base64," + g))] if g else []) + [dict(type="text", text=q)]
            j = http("/v1/chat/completions", dict(messages=[dict(role="user", content=c)], max_tokens=8, temperature=0, seed=42, cache_prompt=False, logprobs=True, top_logprobs=20, chat_template_kwargs=dict(enable_thinking=False)))["choices"][0]
            r.append((key, ((j["message"].get("reasoning_content") or "") + (j["message"].get("content") or "")).strip(), [{str(t["id"]): t["logprob"] for t in x["top_logprobs"]} for x in j["logprobs"]["content"]]))
    except Exception as x: print("ARM %s %s: FAILED %r" % (m, arm, x), flush=True); return None
    finally:
        p.terminate()
        try: p.wait(60)
        except Exception: p.kill(); p.wait()
    json.dump(r, open("%s/%s_%s.json" % (O, m, arm), "w")); return r
def tv(p, q): f = lambda d, t: math.exp(d[t]) if t in d else 0.0; return 0.5 * sum(abs(f(p, t) - f(q, t)) for t in set(p) | set(q))
def far(a, b):
    """largest moved share up to and including the first differing token (greedy path the same up to there)"""
    best = lambda L: [max(d, key=d.get) for d in L]; x, y = best(a), best(b); n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]: n += 1
    return max(tv(a[i], b[i]) for i in range(min(n + 1, len(a), len(b))))
def show(m, arm, r):
    if not r: return
    by = {}
    for key, t, L in r: by.setdefault(key, []).append(L)
    out = []
    for key, v in by.items():
        seen = []; s = ""
        for L in v: seen += [] if L in seen else [L]; s += chr(97 + seen.index(L))
        out.append("%s %s (first against later %s)" % (key, s, " ".join("%.3f" % far(v[0], x) for x in v[1:])) if len(v) > 1 else "%s %s" % (key, s))
    print("ARM %-4s %-18s %s" % (m, arm, " | ".join(out)), flush=True)
A, B, G, Y = [("pic%d" % i, P[i][1], Q) for i in range(4)]; TXT = ("text", None, LONG); S = ("short", None, "Name three colours.")
REP = [A, A, A, S, A, B, A, B, A, TXT, TXT, S, TXT, S, A]; REPT = [TXT, TXT, TXT, A, A, A]
PL = os.environ.get("PRELOAD", ""); pre = lambda x: "LD_PRELOAD=" + PL + " " + x
ARMS = [("base", (), ""), ("base2", (), ""), ("encoder_cpu", ("--no-mmproj-offload",), ""), ("embd", (), "MTMD_DEBUG_EMBEDDINGS=1"), ("no_reuse", (), "LLAMA_GRAPH_REUSE_DISABLE=1"), ("ckpt0", ("-ctxcp", "0"), ""), ("fa_off", ("-fa", "off"), ""),
        ("mmap", ("--load-mode", "mmap"), ""), ("t1", ("-t", "1", "-tb", "1"), ""), ("ub512", ("-ub", "512", "-fitu", "off"), ""), ("no_warmup", ("--no-warmup",), ""), ("no_layer_major", (), "LLAMA_MOE_LAYER_MAJOR=0"), ("no_op_offload", ("--no-op-offload",), ""), ("no_host", ("--no-host",), "")]
ARMS += {"vulkan": [("no_fusion", (), "GGML_VK_DISABLE_FUSION=1"), ("no_graph_opt", (), "GGML_VK_DISABLE_GRAPH_OPTIMIZE=1"), ("no_replay", (), "GGML_VK_DISABLE_GRAPH_REPLAY=1"), ("no_async", (), "GGML_VK_DISABLE_ASYNC=1"), ("no_coopmat", (), "GGML_VK_DISABLE_COOPMAT=1"), ("no_intdot", (), "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1"), ("no_ring", (), "GGML_VK_UPLOAD_RING_MIB=0"), ("no_f16", (), "GGML_VK_DISABLE_F16=1")],
         "rocm": [("no_fusion", (), "GGML_CUDA_DISABLE_FUSION=1"), ("no_graphs", (), "GGML_CUDA_DISABLE_GRAPHS=1"), ("no_graph_opt", (), "GGML_CUDA_GRAPH_OPT=0"), ("blocking", (), "HIP_LAUNCH_BLOCKING=1 CUDA_LAUNCH_BLOCKING=1 AMD_SERIALIZE_KERNEL=3"), ("no_sdma", (), "HSA_ENABLE_SDMA=0"), ("no_pinned", (), "GGML_CUDA_NO_PINNED=1")]}[KIND]
if PL: ARMS += [("mem00", (), pre("POISON_MEM=0x00")), ("mem3c", (), pre("POISON_MEM=0x3c")), ("membc", (), pre("POISON_MEM=0xbc")), ("comp00", (), pre("POISON_COMP=0x00")), ("comp3c", (), pre("POISON_COMP=0x3c")), ("both00", (), pre("POISON_MEM=0x00 POISON_COMP=0x00")), ("cram0", ("-cram", "0"), ""),
        ("trace", (), pre("TRACE=%s/trace_MODEL.txt" % O)), ("trace_mem00", (), pre("TRACE=%s/trace_mem00_MODEL.txt POISON_MEM=0x00" % O))]
ARMS += [("allfit_off", (), "LLAMA_QSA_ALLFIT_BYPASS=0"), ("group1", (), "LLAMA_QSA_PROMPT_GROUP=1"), ("allfit_off_membc", (), pre("LLAMA_QSA_ALLFIT_BYPASS=0 POISON_MEM=0xbc"))]
only = os.environ.get("ONLY", ""); ARMS = [x for x in ARMS if not only or x[0] in only.split(",")]
for m in filter(None, os.environ.get("ARM_MODELS", "").split(",")):
    for arm, args, env in ARMS: show(m, arm, run(m, arm, REPT if arm.startswith("trace") else REP, args, env.replace("MODEL", m)))
# distance to the processor: every picture and question alone in a fresh card server, all in one card server, all in one processor server (it moves 0.000 between the two)
QS = [Q, "Which shape is in this picture: circle, square or triangle? Answer with one word.", "Which colour does the shape in this picture have: red, green, blue or yellow? Answer with one word."]
for m in filter(None, os.environ.get("REF_MODELS", "").split(",")):
    todo = [("pic%d q%d" % (i, k), P[i][1], q) for i in range(4) for k, q in enumerate(QS)]
    c = run(m, "cpu", todo + todo[:2], gpu=False); c1 = run(m, "cpu_t8", todo, ("-t", "8", "-tb", "8", "-ub", "256"), gpu=False); g = run(m, "card_all", todo + todo[:2]); g2 = run(m, "card_back", todo[::-1]); al = [run(m, "alone%d" % k, [x]) for k, x in enumerate(todo)]
    if not c or not g: continue
    g2 = g2[::-1] if g2 else None; row = lambda n, v: print("REF %-4s %-34s median %.3f largest %.3f | %s" % (m, n, sorted(v)[len(v) // 2], max(v), " ".join("%.3f" % x for x in v)), flush=True) if v and None not in v else None; one = lambda x: x[0][2] if x else None
    n = len(todo); row("processor again", [far(c[i][2], c[n + i][2]) for i in range(2)]); c1 and row("processor, other micro-batch", [far(c[i][2], c1[i][2]) for i in range(n)])
    if all(al): row("card alone against processor", [far(c[i][2], one(al[i])) for i in range(n)]); row("card alone against card in a row", [far(one(al[i]), g[i][2]) for i in range(n)])
    row("card in a row against processor", [far(c[i][2], g[i][2]) for i in range(n)]); g2 and row("card, other order, against processor", [far(c[i][2], g2[i][2]) for i in range(n)]); g2 and row("card in a row against other order", [far(g[i][2], g2[i][2]) for i in range(n)])
    for i in range(n): print("TEXT %s %s | processor: %s | card in a row: %s | alone: %s" % (m, todo[i][0], c[i][1][:70], g[i][1][:70], (al[i][0][1] if al[i] else "-")[:70]), flush=True)
C = dict(red=(220, 30, 30), orange=(250, 140, 20), blue=(40, 60, 220), green=(30, 160, 60), yellow=(240, 200, 20), purple=(130, 40, 170))
def check(t, col, shape):
    t = t.lower(); other = [c for c in C if c != col and re.search(r"\b%s\b" % c, t)] + [x for x in ("circle", "square", "triang") if not shape.startswith(x) and x in t]; return "WRONG" if other else "ok" if re.search(r"\b%s\b" % col, t) or shape[:6] in t else "?"
for m in filter(None, os.environ.get("FIRST_MODELS", "").split(",")):
    todo = [("%s %s" % (col, sh), ns["png"]([(sh, 384, 256, 160, C[col])]), Q, col, sh) for sh in ("circle", "square", "triangle") for col in ("red", "orange", "blue", "purple")]; bad = {}
    for where, r in (("first", [(run(m, "first%d" % k, [x[:3]]) or [None])[0] for k, x in enumerate(todo)]), ("second", (lambda r: r[1::2] if r else [])(run(m, "twice", [y for x in todo for y in (x[:3], x[:3])]))), ("processor", run(m, "first_cpu", [x[:3] for x in todo], gpu=False) if os.environ.get("FIRST_CPU") else [])):
        for x, a in zip(todo, r or []):
            if a: v = check(a[1], x[3], x[4]); bad[where] = bad.get(where, 0) + (v == "WRONG"); print("FIRST %s %s %-16s %-5s %s | %s" % (m, where, x[0], v, a[1][:60], " ".join("/".join("%s:%.2f" % (t, math.exp(q)) for t, q in sorted(l.items(), key=lambda z: -z[1])[:2]) for l in a[2][2:6])), flush=True)
    print("FIRST %s wrong names of %d: %s" % (m, len(todo), bad), flush=True)
def col(r): return "%-34s %s" % (r[0][1][:34], " ".join("/".join("%s:%.4f" % (t, math.exp(q)) for t, q in sorted(l.items(), key=lambda z: -z[1])[:2]) for l in r[0][2][2:6])) if r else "-"
for m in filter(None, os.environ.get("DECIDE_MODELS", "").split(",")):   # the deciding request (red circle, open question), alone in a fresh server, as often as DECIDE says; with no switch, then with one switch each
    for k in range(int(os.environ.get("DECIDE", "6"))): print("DECIDE %s fresh %d: %s" % (m, k + 1, col(run(m, "decide%d" % k, [A]))), flush=True)
    for arm, args, env in (("no_warmup", ("--no-warmup",), ""), ("encoder_cpu", ("--no-mmproj-offload",), ""), ("no_fusion", (), "GGML_VK_DISABLE_FUSION=1"), ("no_coopmat", (), "GGML_VK_DISABLE_COOPMAT=1"), ("fa_off", ("-fa", "off"), ""), ("allfit_off", (), "LLAMA_QSA_ALLFIT_BYPASS=0"), ("allfit_off_nocoop", (), "LLAMA_QSA_ALLFIT_BYPASS=0 GGML_VK_DISABLE_COOPMAT=1")):
        if os.environ.get("DECIDE_ONLY") and arm not in os.environ["DECIDE_ONLY"].split(","): continue
        for k in range(2): print("DECIDE %s %s %d: %s" % (m, arm, k + 1, col(run(m, "decide_%s%d" % (arm, k), [A], args, env))), flush=True)
print("STATE OVER %s %.0f s" % (N, time.time() - T0), flush=True)
