# writing speed of Gemma 4 E2B under Windows with GGML_VK_FA_DIRECT_512=2 ("new"), unset ("off") and unset again ("same"): before any long prompt, right after a prompt of 31K tokens, and 25 s later. The new shader only runs for 64 rows and more, so writing should not change. Limit fixed before the run: 0.99 before a long prompt
import statistics as st
os.environ.pop("GGML_VK_FA_DIRECT_512", None); Z = []; PORT = [18600]
def go(n, rnd):
    PORT[0] += 1; port = PORT[0]; f = O + "/srv_w6_%s_%d.log" % (n, rnd); e = dict(os.environ, LLAMA_GRAMMAR_INDEX="1", LLAMA_GRAMMAR_TILES="1", **({"GGML_VK_FA_DIRECT_512": "2"} if n == "new" else {})); e["PATH"] = os.pathsep.join([os.path.dirname(B["vk"]), e["PATH"]])
    c = [B["vk"], "-m", os.path.join(W, M), "--host", "127.0.0.1", "--port", str(port)] + "--parallel 4 --flash-attn on --no-context-shift -c 131072 -ngl -1 --fit off --metrics --kv-unified --threads 2 --jinja --verbosity 4 --device Vulkan0 --load-mode none --spec-draft-device Vulkan0 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 4 --model-draft".split() + [os.path.join(W, D)]
    r = dict(arm=n, round=rnd); Z.append(r); q = subprocess.Popen(c, stdout=open(f, "wb"), stderr=subprocess.STDOUT, env=e)
    def write(k):
        w = [post(port, "/v1/chat/completions", dict(messages=[dict(role="user", content=m)], max_tokens=384, temperature=0, seed=1, cache_prompt=False)) for m in ("Write a story about a lighthouse keeper who finds a map.", "Explain how a heat pump works, step by step.")]
        r[k] = round(sum(y["timings"]["predicted_n"] for y in w) / sum(y["timings"]["predicted_ms"] for y in w) * 1000, 1); r["words " + k] = hashlib.sha256("".join(str(y["choices"][0]["message"]) for y in w).encode()).hexdigest()[:6]
    try:
        t = time.time()
        while True:
            if q.poll() is not None or time.time() - t > 240: raise RuntimeError("no server %s" % q.poll())
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2); break
            except OSError: time.sleep(0.5)
        post(port, "/completion", dict(prompt=text(1500, 1), n_predict=8, temperature=0, cache_prompt=False)); write("warm-up"); write("before 1"); write("before 2")
        r["p31k"] = round(post(port, "/completion", dict(prompt=text(31000, 7), n_predict=8, temperature=0, cache_prompt=False))["timings"]["prompt_per_second"]); write("right after"); time.sleep(25); write("25 s later")
    except Exception as x: r["error"] = repr(x)[:200]
    finally: q.kill(); q.wait(); say("W6", json.dumps(r)); time.sleep(3)
for rnd in range(4):
    o = ["off", "new", "same"]; [go(n, rnd) for n in o[rnd % 3:] + o[:rnd % 3]]
bad = any("error" in r for r in Z)
for k in ("before 1", "before 2", "right after", "25 s later", "p31k"):
    a = {n: [r[k] for r in Z if r["arm"] == n and k in r] for n in ("off", "new", "same")}
    if all(a.values()): m = {n: st.median(v) for n, v in a.items()}; say("W6SUM", k, "new/off %.3f same/off %.3f" % (m["new"] / m["off"], m["same"] / m["off"]), a)
json.dump(Z, open(O + "/w6.json", "w"), indent=1)
if bad: raise SystemExit(1)
