"""mem2.py BIN MODELDIR OUT: row 968. Studio's new launches of Inkling 2 Mini on Vulkan, as a whole session, with the memory of the card read every 50 ms.
used = VRAM + GTT above the start (an integrated GPU has both; pinned host buffers count too, so this is an upper bound for a discrete card)."""
import glob, importlib.util, json, os, re, subprocess, sys, threading, time, urllib.request
D, MD, O = sys.argv[1:4]; os.makedirs(O, exist_ok=True); T0 = time.time(); LIMIT = float(os.environ.get("LIMIT", "8700"))
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mem.py")).read(); exec(s[s.index("import glob"):s.index("def run(")].replace("sys.argv[1:4]", "sys.argv[1:4]"))
p = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pics.py"), encoding="utf-8").read(); ns = {}; exec("import base64, json, math, os, re, struct, zlib\nW, H = 768, 512\n" + p[p.index("c = lambda t, d"):p.index('Q = "Which shape')], ns); PIC = ns["P"][0][1]
def split(): return tuple(sum(int(open(d + "/mem_info_%s_used" % k).read()) for d in card) / 1048576 for k in ("vram", "gtt"))
def run(tag, limit, argv, fill):
    if time.time() - T0 > LIMIT: print("SKIPPED (time)", tag, flush=True); return
    port = free(); lp = "%s/%s.log" % (O, tag); time.sleep(2); u0 = split(); peak = {}; stop = []; phase = ["load"]
    a = [x if not x.endswith(".gguf") else MD + "/" + x for x in argv.split()]
    P = subprocess.Popen([D + "/llama-server", *a, "--host", "127.0.0.1", "--port", str(port)], stdout=open(lp, "wb"), stderr=subprocess.STDOUT, env=E, cwd=D)
    def watch():
        while not stop:
            v = split(); u = (v[0] + v[1] - sum(u0), v[0] - u0[0], v[1] - u0[1])
            if u[0] > peak.get(phase[0], (0,))[0]: peak[phase[0]] = u
            time.sleep(0.05)
    threading.Thread(target=watch, daemon=True).start()
    def http(path, b=None, t=3000): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
    def ids(n, k=0): return http("/tokenize", dict(content=("Session %d. " % k) + text(n // 20)))["tokens"][:n]
    def ask(n, k=0, gen=96): j = http("/completion", dict(prompt=ids(n, k), n_predict=gen, temperature=0, seed=1, cache_prompt=True, ignore_eos=True)); t = j["timings"]; return (t["prompt_n"], round(t["prompt_per_second"], 1), round(t["predicted_per_second"], 2))
    r = []; err = ""
    try:
        t0 = time.time()
        while True:
            if P.poll() is not None or time.time() - t0 > 900: raise RuntimeError("no start: " + open(lp, errors="replace").read()[-300:])
            try: http("/health", t=3); break
            except Exception: time.sleep(0.3)
        phase[0] = "8k"; r.append(ask(8000)); phase[0] = "picture"
        http("/v1/chat/completions", dict(messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/png;base64," + PIC)), dict(type="text", text="Which shape is this?")])], max_tokens=48, temperature=0))
        phase[0] = "30k"; r.append(ask(30000, 1)); phase[0] = "4 chats"; out = []; th = [threading.Thread(target=lambda k=k: out.append(ask(5000, 2 + k))) for k in range(4)]; [t.start() for t in th]; [t.join() for t in th]; r += out
        phase[0] = "full"; r.append(ask(fill, 9, 64))
    except Exception as x: err = repr(x)[:300]
    stop.append(1); P.terminate()
    try: P.wait(60)
    except Exception: P.kill(); P.wait()
    s = open(lp, errors="replace").read(); top = max(v[0] for v in peak.values()); buf = [(a, b, float(c)) for a, b, c in re.findall(r"(\S+)\s+(model|KV|RS|compute|output) buffer size\s*=\s*([\d.]+) MiB", s)]
    row = dict(tag=tag, limit=limit, peak={k: [round(x) for x in v] for k, v in peak.items()}, left=round(limit - top), r=r, buf=buf, err=err); open(O + "/rows2.jsonl", "a").write(json.dumps(row) + "\n")
    print("ROW2 %-14s limit %d highest %d left %d | by phase %s | %s %s" % (tag, limit, top, limit - top, {k: round(v[0]) for k, v in peak.items()}, r, err), flush=True)
B = "--flash-attn on --no-context-shift -ngl -1 --fit off --metrics --kv-unified --jinja -lv 4 --mmproj mmproj-F16.gguf --device Vulkan0 --load-mode none --parallel 4 "
Q8 = "--cache-type-k q8_0 --cache-type-v q8_0 "; DS = "--model-draft dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 2 --spec-draft-n-ubatch 64 --no-spec-draft-backend-sampling "; Q4, IQ2 = "-m Inkling-2-Mini-UD-Q4_K_XL.gguf ", "-m Inkling-2-Mini-UD-IQ2_XXS.gguf "
run("iq2_16gb_new", 15754, IQ2 + B + Q8 + "-c 189184 --spec-default --ctx-checkpoints 4", 180000)
run("q4_24gb_new", 23851, Q4 + B + Q8 + "-c 172288 --spec-default --ctx-checkpoints 4", 164000)
run("q4ds_24gb_new", 23851, Q4 + B + Q8 + DS + "-c 124416 --ctx-checkpoints 4", 116000)
run("q4_24gb_today", 23851, Q4 + B + Q8 + "-c 44544 --spec-default --ctx-checkpoints 4", 40000)
run("iq2_16gb_today", 15754, IQ2 + B + Q8 + "-c 48896 --spec-default --ctx-checkpoints 4", 44000)
run("q4_32gb_new", 32292, Q4 + B + "-c 290560 --cache-ram 11080 --spec-default --ctx-checkpoints 2", 200000)
run("q4ds_32gb_new", 32292, Q4 + B + DS + "-c 247808 --cache-ram 11576 --ctx-checkpoints 2", 120000)
print("MEM OVER %.0f s" % (time.time() - T0), flush=True)
