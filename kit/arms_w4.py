# writing speed with ROCm on Windows: old = b13729-mix-8561dd4, new = this package, same = old a second time (noise); short question and after 8K tokens. Limit fixed before the run: 0.99
import statistics as st
OLD = "b13729-mix-8561dd4"; NEWU = U; U = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-" % (OLD, OLD); B["old"] = pkg("rocm-gfx1151", "old"); U = NEWU; B["new"] = B["roc"]; B["same"] = B["old"]
import math
A = [("old", {}), ("new", {}), ("same", {})]; X = {0: [], 8: []}; TX = {}; ERR = []; NTOK = {}
def start(n, env, rnd):
    port = 18800 + rnd * 10 + [a for a, _ in A].index(n); f = O + "/srv_guard_%s_%d.log" % (n, rnd); e = dict(os.environ, LLAMA_GRAMMAR_INDEX="1", LLAMA_GRAMMAR_TILES="1", **env); e["PATH"] = os.pathsep.join([os.path.dirname(B[n])] + RT + [e["PATH"]])
    c = [B[n], "-m", os.path.join(W, M), "--host", "127.0.0.1", "--port", str(port)] + "--parallel 4 --flash-attn on --no-context-shift -c 131072 --cache-ram 4096 -ngl -1 --fit off --metrics --kv-unified --threads 2 --jinja --verbosity 4 --device ROCm0 --load-mode none --spec-draft-device ROCm0 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 4 --model-draft".split() + [os.path.join(W, D)]
    return subprocess.Popen(c, stdout=open(f, "wb"), stderr=subprocess.STDOUT, env=e), port, f
def ask(port, p, n): return post(port, "/completion", dict(prompt=p, n_predict=n, temperature=0, seed=1))
for rnd in range(3):   # three fresh starts of all three servers; every prompt goes to all of them, one after the other, in rotating order
    if time.time() - T0 > 1250: say("no time for round", rnd); break
    o = A[rnd:] + A[:rnd]; sv = {}
    try:
        for n, e in o:
            sv[n] = start(n, e, rnd); t = time.time()
            while True:
                if sv[n][0].poll() is not None or time.time() - t > 240: raise RuntimeError("no server %s %s" % (n, sv[n][0].poll()))
                try: urllib.request.urlopen("http://127.0.0.1:%d/health" % sv[n][1], timeout=2); break
                except OSError: time.sleep(0.5)
        for w in (900, 901, 902): [ask(sv[n][1], text(8200, w), 8) for n, _ in o]
        for i in range(14):
            for k, size in ((0, 0), (8, 8200)):
                q = "Chat %d. Summarize these entries, then write a long story about them.\n" % (rnd * 1000 + i * 10 + k) + text(size or 60, 50 + rnd * 200 + i * 2 + (k > 0)) + "\nSummary and story:"; g_ = {}; j = (i + k // 8) % 3
                for n, _ in A[j:] + A[:j]:
                    z = post(sv[n][1], "/completion", dict(prompt=q, n_predict=224, temperature=0, seed=1, ignore_eos=True)); x = z["timings"]; g_[n] = x["predicted_per_second"]; NTOK[k] = x["prompt_n"]; TX.setdefault((rnd, i, k), set()).add(z["content"])
                    if k and x.get("cache_n", 0) > 0.03 * x["prompt_n"]: raise RuntimeError("cached prompt")
                X[k].append((rnd, g_))
    except Exception as x: ERR.append("round %d %r" % (rnd, x)); say("ERROR", ERR[-1])
    finally:
        for n, (q, _, f) in sv.items(): q.kill(); q.wait(); L = open(f, encoding="utf-8", errors="replace").read(); say("SERVER", n, rnd, "prompts saved", len(re.findall(r"saving prompt|prompt cache.*sav|cache state", L)), "dropped for RAM", L.count("short of RAM"))
        time.sleep(2)
json.dump(X, open(O + "/guard.json", "w")); BAD = list(ERR)
for k in (0, 8):
    for a, b in (("new", "old"), ("same", "old")):
        d = [math.log(g_[a] / g_[b]) for _, g_ in X[k]]
        if len(d) < 30: BAD.append("%dK too few" % k); continue
        m = sum(d) / len(d); se = (sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d)) ** 0.5; r = math.exp(m); per = [math.exp(st.mean(math.log(g_[a] / g_[b]) for r_, g_ in X[k] if r_ == q)) for q in sorted({r_ for r_, _ in X[k]})]
        ok = a != "new" or r >= 0.99; say("LIMIT", "%dK (%d tokens)" % (k, NTOK[k]), a, "/", b, "%.4f" % r, "standard error %.4f" % se, "pairs", len(d), "per start", ["%.4f" % x for x in per], "median tokens/s", {n: round(st.median(g_[n] for _, g_ in X[k]), 1) for n in (a, b)}, "PASS" if ok else "FAIL"); ok or BAD.append("%dK %s/%s %.4f" % (k, a, b, r))
say("WORDS", "prompts with one answer from all three", sum(len(v) == 1 for v in TX.values()), "of", len(TX)); say("VERDICT", "PASS" if not BAD else "NOT PASSED: " + "; ".join(BAD))
if BAD: raise SystemExit(1)
