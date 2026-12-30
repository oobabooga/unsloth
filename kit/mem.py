"""mem.py BIN MODELDIR OUT: row 968. What does Inkling 2 Mini really allocate on Vulkan per context, chats and K/V type, and what does the prompt cost across the chunk border? One line of JSON per server start in OUT/rows.jsonl."""
import glob, json, os, re, socket, subprocess, sys, time, urllib.request
D, MD, O = sys.argv[1:4]; os.makedirs(O, exist_ok=True); T0 = time.time(); LIMIT = float(os.environ.get("LIMIT", "8400")); R = open(O + "/rows.jsonl", "a")
card = [d for d in glob.glob("/sys/class/drm/card*/device") if os.path.exists(d + "/mem_info_vram_used") and open(d + "/vendor").read().strip() == "0x1002"]
def used(): return sum(int(open(d + "/mem_info_%s_used" % k).read()) for d in card for k in ("vram", "gtt")) / 1048576
def free():
    with socket.socket() as x: x.bind(("127.0.0.1", 0)); return x.getsockname()[1]
W = "The keeper of lighthouse %d wrote down wind %d and tide %d before the evening boat left for island %d. "
def text(n): return "".join(W % (i, i * 7 % 97, i * 13 % 89, i % 31) for i in range(n))
E = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}; E["LD_LIBRARY_PATH"] = D
def run(tag, model, args, prompts=(), gen=128):
    if time.time() - T0 > LIMIT: print("SKIPPED (time)", tag, flush=True); return
    port = free(); lp = "%s/%s.log" % (O, tag); u0 = used(); peak = [0.0]; row = dict(tag=tag, model=model, args=args, before=round(u0))
    p = subprocess.Popen([D + "/llama-server", "-m", MD + "/" + model, "--mmproj", MD + "/mmproj-F16.gguf", "--jinja", "--flash-attn", "on", "--no-context-shift", "--device", "Vulkan0", "-lv", "4", *args, "--host", "127.0.0.1", "--port", str(port)], stdout=open(lp, "wb"), stderr=subprocess.STDOUT, env=E, cwd=D)
    def http(path, b=None, t=2400): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None or time.time() - t0 > 900: row["error"] = open(lp, errors="replace").read()[-300:]; break
            try: http("/health", t=3); break
            except Exception: time.sleep(0.3)
        if "error" not in row:
            time.sleep(1); row["loaded"] = round(used() - u0); row["p"] = []
            for n in prompts:
                ids = http("/tokenize", dict(content=text(n // 20)))["tokens"][:n]; j = http("/completion", dict(prompt=ids, n_predict=gen, temperature=0, seed=1, cache_prompt=False, ignore_eos=True, return_tokens=True)); t = j["timings"]
                row["p"].append(dict(n=t["prompt_n"], pp=round(t["prompt_per_second"], 1), tg=round(t["predicted_per_second"], 2), used=round(used() - u0), ids=j.get("tokens", [])[:64]))
    except Exception as x: row["error"] = repr(x)
    finally:
        p.terminate()
        try: p.wait(60)
        except Exception: p.kill(); p.wait()
    s = open(lp, errors="replace").read(); row["buf"] = [(a, b, float(c)) for a, b, c in re.findall(r"(\S+)\s+(model|KV|RS|compute|output) buffer size\s*=\s*([\d.]+) MiB", s) if a != "CPU"]; row["ngl"] = re.findall(r"offloaded (\d+/\d+) layers", s)[-1:]; row["splits"] = re.findall(r"graph splits = (\d+[^\n]*)", s)[:2]
    R.write(json.dumps(row) + "\n"); R.flush(); c = [x for x in row["buf"] if x[0].startswith("Vulkan0")]
    print("ROW %-26s loaded %5s ngl %s compute %s KV %s model %.0f splits %s | %s %s" % (tag, row.get("loaded"), "".join(row["ngl"]), [x[2] for x in c if x[1] == "compute"], round(sum(x[2] for x in c if x[1] in ("KV", "RS")), 1), sum(x[2] for x in c if x[1] == "model"), row["splits"][-1:], [(x["n"], x["pp"], x["tg"], x["used"]) for x in row.get("p", [])], row.get("error", "")[-200:]), flush=True)
    time.sleep(1)
Q4, IQ2 = "Inkling-2-Mini-UD-Q4_K_XL.gguf", "Inkling-2-Mini-UD-IQ2_XXS.gguf"
l = subprocess.run([D + "/llama-server", "--list-devices"], capture_output=True, text=True, env=E); l = l.stdout + l.stderr; print(l[-300:]); FREE = int(re.findall(r"Vulkan0:.*?(\d+) MiB free", l)[0]); print("FREE", FREE, "card", card, flush=True)
kv = lambda t: [] if t == "f16" else ["--cache-type-k", t, "--cache-type-v", t]
CTX = [16384, 32768, 44544, 57856, 65536, 72704, 81920, 116736, 144128, 208896]
full = lambda c, np, t: ["-c", str(c), "--parallel", str(np), *(["--kv-unified"] if np > 1 else []), *kv(t), "-ngl", "-1", "--fit", "off", "--load-mode", "none"]
P = [8000, 40000]
for c in CTX: run("q4_np4_q8_%d" % c, Q4, full(c, 4, "q8_0"), P if c in (44544, 57856, 81920, 116736, 144128) else ())
for sim, tag in ((15754, "16"),):   # a 16 GB card: everything above it is taken away by the fit target
    T = str(FREE - sim + 512)
    for c, np in ((32768, 1), (72704, 1), (72704, 2), (144128, 1), (208896, 2)): run("q4_fit%s_np%d_%d" % (tag, np, c), Q4, ["-c", str(c), "--parallel", str(np), *(["--kv-unified"] if np > 1 else []), "--fit", "on", "--fit-target", T, "--no-mmproj-offload"], (8000, 30000))
for c in (16384, 32768, 57856, 72704, 81920, 144128): run("q4_np1_f16_%d" % c, Q4, full(c, 1, "f16"), (8000,) if c in (32768, 144128) else ())
for c in (32768, 72704, 144128): run("q4_np2_f16_%d" % c, Q4, full(c, 2, "f16"))
for c in (48896, 81920, 158976): run("iq2_np4_q8_%d" % c, IQ2, full(c, 4, "q8_0"), P)
run("q4_np4_q8_144128_full", Q4, full(144128, 4, "q8_0"), (140000,), 64); run("q4_np4_q8_44544_again", Q4, full(44544, 4, "q8_0"), P); run("q4_np4_q8_81920_again", Q4, full(81920, 4, "q8_0"), P)
print("MEM OVER %.0f s" % (time.time() - T0), flush=True)
