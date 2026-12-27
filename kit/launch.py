# SPDX-License-Identifier: AGPL-3.0-only
"""launch.py BINDIR MODELDIR OUT: one launch of Qwen4-35B-A3B UD-IQ3_XXS as on an 8 GB Radeon card, with and without its built-in drafter: does it start, are the replies sensible, does the drafter guess as often as on another card? No speed."""
import ctypes, glob, json, lzma, os, re, subprocess, sys, time, urllib.request
BIN, MD, OUT = map(os.path.abspath, sys.argv[1:4]); C = json.load(open("c.json"))["plans"]["iq3v08_r32"]; REF = json.load(open("ref.json")); PORT = 18763
h = ctypes.CDLL(sorted(glob.glob(BIN + "/libamdhip64.so*"))[0]); f, t = ctypes.c_size_t(), ctypes.c_size_t(); h.hipInit(0); h.hipMemGetInfo(ctypes.byref(f), ctypes.byref(t)); FREE = f.value >> 20; print("free", FREE, "of", t.value >> 20, "MiB", flush=True)
def http(u, b=None, t=1500): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/%s" % (PORT, u), data=json.dumps(b).encode() if b else None, headers={"Content-Type": "application/json", "Authorization": "Bearer localtest"}), timeout=t).read())
code = lzma.open("src.txt.xz").read().decode(); wiki = lzma.open("wiki.txt.xz").read().decode(); R = {}; os.makedirs(OUT + "/slots", exist_ok=True); open(OUT + "/key.txt", "w").write("localtest\n")
def arm(name, draft):
    v = [x.replace("@F:", MD + "/").replace("@SLOTS", OUT + "/slots").replace("@KEY", OUT + "/key.txt") for x in C["argv"]]; v[v.index("--fit-target") + 1] = str(max(864, FREE - 7842 + 864))   # the plan of a card with 7,842 MiB free: the rest of this machine's memory stays free
    v[v.index("--moe-cache-mib") + 1] = "2575" if draft else "3598"   # what "auto" takes on an 8 GB card; here auto sees 100 GiB and takes no cache
    if draft: i = v.index("--spec-type"); v[i:i + 2] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-sampling", "probabilistic"]
    env = {k: x for k, x in os.environ.items() if not re.match(r"(LLAMA_|GGML_)", k)}; env.update(C["env"], LLAMA_MOE_LAYER_MAJOR_POOL_MIB="416", GGML_CUDA_GRAPH_RESERVE_MIB="416", LLAMA_MOE_LAYER_MAJOR_LOG="1", LD_LIBRARY_PATH=BIN, ROCR_VISIBLE_DEVICES="0")
    lf = OUT + "/srv_%s.log" % name; p = subprocess.Popen([BIN + "/llama-server"] + v + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=env); r = R[name] = {"text": {}, "argv": v, "draft": {}}; t0 = time.time()
    try:
        while True:
            if p.poll() is not None: raise RuntimeError("server ended rc %s" % p.returncode)
            if time.time() - t0 > 900: raise RuntimeError("not ready after 900 s")
            try:
                if http("health", t=5)["status"] == "ok": break
            except OSError: time.sleep(1)
        T = http("tokenize", {"content": code})["tokens"]; W = http("tokenize", {"content": wiki, "add_special": True})["tokens"]
        def ask(q, n): j = http("v1/chat/completions", dict(messages=[dict(role="user", content=q)], max_tokens=n, temperature=0, seed=1)); m = j["choices"][0]["message"]; return (m.get("reasoning_content") or "") + " | " + (m.get("content") or ""), j["timings"]
        def comp(ids, n): j = http("completion", dict(prompt=ids, n_predict=n, temperature=0, top_k=1, seed=1, cache_prompt=True, ignore_eos=True, return_tokens=True)); r["tok"] = j["tokens"]; return j["content"], j["timings"]
        Q = [("chat", lambda: ask("Explain how a hash table finds a value, including collisions and one small example.", 200)), ("w0", lambda: ask("Write about how a heat pump works.", 200)), ("w1", lambda: ask("Write about a recipe for lentil soup.", 200)), ("p8k", lambda: comp(T[20000:28192], 500)), ("long", lambda: comp(W[42000:69000], 500)), ("sum", lambda: ask("Give only the number: 17 * 23.", 300))]
        for k, fn in Q: r["text"][k], m = fn(); r["draft"][k] = [m.get("draft_n_accepted", 0), m.get("draft_n", 0)]; print(name, k, "accepted / guessed", r["draft"][k], "prompt", m["prompt_n"], "writing %.1f tokens/s" % m["predicted_per_second"], "|", repr(r["text"][k][:160]), flush=True)
    except Exception as x: r["err"] = repr(x)[:500]; print("ERROR", name, r["err"], "\n".join(open(lf, errors="replace").read().splitlines()[-15:]), flush=True)
    p.terminate()
    try: p.wait(60)
    except Exception: p.kill(); p.wait()
    r.pop("tok", None); L = open(lf, errors="replace").read(); r["alloc_fail"] = [x[:200] for x in L.splitlines() if re.search(r"growth failed|not enough device|out of memory|failed to alloc", x, re.I)][:5]; r["cache"] = [x[:220] for x in L.splitlines() if re.search(r"MoE cache size|moe cache auto|layer-major: |MoE cache:|cache hit", x)][:8]; print(name, "failed allocations", r["alloc_fail"], *r["cache"], sep="\n  ", flush=True)
arm("none", False); arm("draft", True); json.dump(R, open(OUT + "/launch.json", "w"), indent=1)
D, N = R["draft"], R["none"]; bad = [x for x in (D.get("err"), N.get("err")) if x] + D["alloc_fail"] + N["alloc_fail"] + ["no expert cache " + k for k, x in R.items() if not any("MoE cache size =" in y for y in x["cache"])]
if not bad:
    K = [k for k in REF["draft"] if k in D["draft"]]; a, g = (sum(D["draft"][k][i] for k in K) for i in (0, 1)); A, G = (sum(REF["draft"][k][i] for k in K) for i in (0, 1))
    if not g: bad.append("the drafter never guessed")
    else:
        print("DRAFTER: %d of %d guesses taken = %.3f here, %.3f on the reference card (%s), same requests" % (a, g, a / g, A / G, REF["card"]))
        if a / g < A / G - 0.05: bad.append("the drafter guesses worse than on the reference card")
    same = {k: next((i for i, (x, y) in enumerate(zip(D["text"][k], N["text"][k])) if x != y), "equal") for k in D["text"]}; print("first different character with / without the drafter:", same)
    if "391" not in D["text"]["sum"] or "391" not in N["text"]["sum"]: bad.append("17 * 23 is not 391")
print("VERDICT", "FAIL " + "; ".join(bad) if bad else "PASS: starts, replies, guesses as usual"); sys.exit(1 if bad else 0)
