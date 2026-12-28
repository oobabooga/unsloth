#!/usr/bin/env python3
# real2.py LIBDIR MODEL.gguf NAME OUT ARMS TEXT [extra server arguments...] : replies, saved and parked chats, times. ARMS e.g. on,off,hwq,hwq,off,on
import hashlib, json, os, statistics as st, subprocess, sys, time, urllib.request
L, M, NAME, O, ARMS, TXT = sys.argv[1:7]; X = sys.argv[7:]; os.makedirs(O + "/slots", exist_ok=True); PORT = 18124; T = open(TXT, encoding="utf-8").read()
ENV = {"on": {}, "off": {"HSA_ENABLE_SDMA": "0"}, "hwq": {"GPU_MAX_HW_QUEUES": "1"}}
Q = ["Explain why the sky is blue.", "Write a Python function that merges two sorted lists.", "Name the planets with one fact each.", "Translate to German: The library closes at nine, so we should hurry.", "What is 37 times 48? Show the steps.", "Write a short story about a lighthouse keeper.", "Summarize the rules of chess.", "Write a SQL query that counts orders per customer."]
def post(p, b, t=900): r = urllib.request.Request("http://127.0.0.1:%d/%s" % (PORT, p), json.dumps(b).encode(), {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(r, timeout=t))
def run(tag, env):
    t0 = time.time(); log = open("%s/%s_%s.log" % (O, NAME, tag), "w"); R = {"cells": {}}
    s = subprocess.Popen([L + "/llama-server", "-m", M, "--port", str(PORT), "-c", "49152", "--parallel", "1", "-fa", "on", "--slot-save-path", O + "/slots", "--cache-ram", "6144"] + X, stdout=log, stderr=log, env={**os.environ, "LD_LIBRARY_PATH": ":".join(x for x in (os.environ.get("LDX"), L) if x), **env})
    def ask(name, ids, n=128, **k):
        j = post("completion", dict(prompt=ids, n_predict=n, temperature=0, top_k=1, seed=1, cache_prompt=True, n_probs=2, return_tokens=True, ignore_eos=True, **k)); t = j["timings"]
        R["cells"][name] = dict(tok=j["tokens"], lp=[round(p["logprob"], 5) for p in j["completion_probabilities"]], n=t["prompt_n"], pp=round(t["prompt_per_second"], 1), dec=round(t["predicted_per_second"], 2)); return j["tokens"] * 2
    try:
        while True:
            if s.poll() is not None: return {"err": "ended"}
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2); break
            except Exception: time.sleep(.25)
            if time.time() - t0 > 900: return {"err": "no start"}
        R["load"] = round(time.time() - t0, 1); tk = post("tokenize", {"content": T})["tokens"] * 2
        for i, q in enumerate(Q): ask("q%d" % i, post("tokenize", {"content": post("apply-template", dict(messages=[dict(role="user", content=q)]))["prompt"], "add_special": True, "parse_special": True})["tokens"], 160)
        for i in range(3): ask("p8k%d" % i, tk[30000 + 9000 * i:38192 + 9000 * i], 64)
        A = tk[:30000]; A = A + ask("long", A)
        sha = []
        for i in range(3):   # the K/V goes to the host and back; a second save of the same state must have the same bytes
            post("slots/0?action=save", {"filename": "a%d" % i}); sha.append(hashlib.sha256(open(O + "/slots/a%d" % i, "rb").read()).hexdigest()[:16]); R["state_mib"] = os.path.getsize(O + "/slots/a%d" % i) >> 20; post("slots/0?action=erase", {}); post("slots/0?action=restore", {"filename": "a%d" % i}); os.remove(O + "/slots/a%d" % i)
        R["state"] = sha; A = A + tk[70000:70100]; A = A + ask("after_restore", A)
        for i in range(3):   # another chat, then the long one again: parked in RAM by the server
            B = tk[72000 + 7000 * i:78000 + 7000 * i]; ask("other%d" % i, B, 48); A = A + tk[95000 + 100 * i:95100 + 100 * i]; A = A + ask("back%d" % i, A)
        return R
    except Exception as x: return {"err": repr(x)[:300]}
    finally: s.terminate(); s.wait(); time.sleep(3)
A, seen = {}, {}
for a in ARMS.split(","):
    n = seen.get(a, 0); seen[a] = n + 1; r = A[a + str(n)] = run(a + str(n), ENV[a]); json.dump(A, open("%s/%s.json" % (O, NAME), "w"))
    print("ARM", NAME, a + str(n), r["err"] if "err" in r else dict(load=r["load"], short=round(st.mean(r["cells"]["q%d" % i]["dec"] for i in range(8)), 2), p8k=[r["cells"]["p8k%d" % i]["pp"] for i in range(3)], long=r["cells"]["long"]["pp"], back=[(r["cells"]["back%d" % i]["n"], r["cells"]["back%d" % i]["dec"]) for i in range(3)], state=r["state"], mib=r["state_mib"]), flush=True)
G = {k: v for k, v in A.items() if "err" not in v}; base = next(iter(G), None)
for k, v in G.items():
    if len(set(v["state"])) != 1: print("STATE NOT EQUAL within one start", NAME, k, v["state"])
    if k == base: continue
    d = [c for c in v["cells"] if v["cells"][c]["tok"] != G[base]["cells"][c]["tok"]]; e = max(abs(p - q) for c in v["cells"] if c not in d for p, q in zip(v["cells"][c]["lp"], G[base]["cells"][c]["lp"])) if len(d) < len(v["cells"]) else None
    print("SAME", NAME, k, "against", base, "other replies in", d, "of", len(v["cells"]), "largest difference of a log probability in the others", e, "| state equal", v["state"][0] == G[base]["state"][0], flush=True)
