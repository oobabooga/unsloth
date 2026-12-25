"""Same prompt again and again through llama-server at temperature 0, pauses between replies; compares text and probabilities. argv: SERVER MODEL REPLIES PORT OUT"""
import collections, hashlib, json, os, random, subprocess, sys, time, urllib.request
srv, model, N, port, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; log = open(out + ".server.log", "w")
p = subprocess.Popen([srv, "-m", model, "-ngl", os.environ.get("NGL", "99"), *[x for x in os.environ.get("EXTRA", "").split(",") if x], "-c", "4096", "-np", "1", "--port", str(port), "--host", "127.0.0.1", "--no-webui"], stdout=log, stderr=log)
def call(path, body=None, t=120):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=t).read())
try:
    for _ in range(300):
        try:
            if call("/health", t=3).get("status") == "ok": break
        except Exception: pass
        if p.poll() is not None: print("REPLIES server ended", p.returncode); sys.exit(4)
        time.sleep(1)
    prompt = "Write a short story about a lighthouse keeper who finds a map. " * int(os.environ.get("REP", 12)) + "\nStory:"; R = []; P = []; random.seed(1)
    if os.environ.get("HELLO"): call("/completion", {"prompt": os.environ["HELLO"], "n_predict": 4, "temperature": 0, "cache_prompt": False})   # another prompt first
    for i in range(N):
        if os.environ.get("MIX") and i % 2 == 0: call("/completion", {"prompt": "".join(f"Item {k * (i + 3)} costs {k + i} coins. " for k in range(10 + 7 * i)), "n_predict": 3 + i, "temperature": 0, "cache_prompt": False})   # other cells behind the prompt each time
        time.sleep(random.choice([0, 0.005, 0.02, 0.1])); a = call("/completion", {"prompt": prompt, "n_predict": int(os.environ.get("PRED", 48)), "temperature": 0, "seed": 1, "cache_prompt": i % 2 == 1 and not os.environ.get("FRESH"), "n_probs": 5, "ignore_eos": True})
        pr = [[round(t.get("logprob", 0), 7), [(q.get("id"), round(q.get("logprob", 0), 7)) for q in t.get("top_logprobs", [])]] for t in a.get("completion_probabilities", [])]
        P.append(pr); R.append((i % 2, a["content"], hashlib.md5(json.dumps(pr).encode()).hexdigest()))
    print("  FIRST read again", [p[0][0] if p else None for p in P[0::2]], "kept", [p[0][0] if p else None for p in P[1::2]], flush=True)
    for side, nm in ((0, "whole prompt read again"), (1, "prompt kept")):
        T = collections.Counter(r[1] for r in R if r[0] == side); H = collections.Counter(r[2] for r in R if r[0] == side); n = sum(T.values())
        print("REPLIES", nm, "replies", n, "text differs", n - T.most_common(1)[0][1], "probabilities differ", n - H.most_common(1)[0][1], "kinds", len(T), len(H), flush=True)
    best = {q: collections.Counter(r[2] for r in R if r[0] == q).most_common(1)[0][0] for q in (0, 1)}; refs = {q: P[[r[2] for r in R].index(best[q])] for q in best}
    for q in refs: print("  COMMON", "prompt kept" if q else "read again", [(x[1][0], x[0]) for x in refs[q][:3]], flush=True)
    for i, r in enumerate(R):
        ref = refs[r[0]]
        if r[2] != best[r[0]]:
            j = next((j for j, (x, y) in enumerate(zip(P[i], ref)) if x != y), -1); print("  ODD reply", i, "prompt kept" if r[0] else "read again", "first other token", j, "logprob", P[i][j][0], "instead of", ref[j][0], "top", P[i][j][1][:2], ref[j][1][:2], flush=True)
finally:
    p.terminate()
    try: p.wait(20)
    except Exception: p.kill()
