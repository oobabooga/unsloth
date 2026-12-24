"""ref.py WORK OUT BINDIR: teacher-forced top-40 log probabilities of known answers after prompts of about 30,000 tokens, plain settings, 16-bit K/V, all layers on the GPU.
Arms: bf16 (the unquantized weights), bf16b (the same at another micro-batch, no flash attention: how far the reference itself moves), q4 (the quantized file, plain settings)."""
import gzip, hashlib, json, lzma, os, re, subprocess, sys, time, urllib.request
W, O, B = sys.argv[1:4]; K = os.path.dirname(os.path.abspath(__file__)); T0 = time.time(); PORT = 18777; NP = 64; SETS = json.load(open(K + "/sets.json")); RAW = {}
REPO = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/"
F = {"bf16": [("BF16/gemma-4-26B-A4B-it-BF16-00001-of-00002.gguf", 49923215552, "56fb42adfb78ab308cd81675bc0f6ce4d4f3d9cccfbff4e9b053713eed976374"), ("BF16/gemma-4-26B-A4B-it-BF16-00002-of-00002.gguf", 581922272, "c79ca03db75b9a8644cf7dca80c248f4957324410547a88cfb5b0c07875516da")],
     "q4": [("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", 17010980576, "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c")]}
ASK = ["Summarise the text above in eight clear sentences.", "List the ten most important facts or functions of the text above, one short line each.", "Explain to a beginner what the text above is about and how its parts belong together.", "Which three parts of the text above are the hardest to understand, and why?"]
def say(*a): print("[%5ds]" % (time.time() - T0), *a, flush=True)
def http(u, b=None, t=1800): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/%s" % (PORT, u), data=json.dumps(b).encode() if b else None, headers={"Content-Type": "application/json"}), timeout=t).read())
def get(k):
    P = []
    for f, n, h in F[k]:
        d = W + "/m/" + os.path.basename(f); os.makedirs(W + "/m", exist_ok=True)
        r = subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-C", "-", "-o", d, REPO + f]); assert r.returncode == 0 and os.path.getsize(d) == n, "download %s rc %s" % (f, r.returncode)
        s = subprocess.run(["sha256sum", d], capture_output=True, text=True).stdout.split()[0]; assert s == h, "sha256 of " + f; say("have", f, "sha256 ok")
    return W + "/m/" + os.path.basename(F[k][0][0])
class Srv:
    def __init__(s, name, model, extra):
        env = {k: v for k, v in os.environ.items() if not re.match(r"(LLAMA_|GGML_|HF_)", k)}; env["LD_LIBRARY_PATH"] = B; s.f = open("%s/srv_%s.log" % (O, name), "w")
        a = [B + "/llama-server", "-m", model, "--parallel", "1", "--no-context-shift", "-c", "32768", "-ngl", "999", "--fit", "off", "--jinja", "--load-mode", "none", "--cache-ram", "0", "--cache-type-k", "f16", "--cache-type-v", "f16", "--reasoning", "on", "--chat-template-kwargs", "{\"preserve_thinking\": false}", "--host", "127.0.0.1", "--port", str(PORT)] + extra; say(" ".join(a))
        s.p = subprocess.Popen(a, stdout=s.f, stderr=subprocess.STDOUT, env=env); t = time.time()
        while time.time() - t < 1200:
            if s.p.poll() is not None: raise SystemExit("server ended rc %s\n%s" % (s.p.returncode, open(s.f.name, errors="replace").read()[-3000:]))
            try:
                if http("health", t=5)["status"] == "ok": break
            except Exception: time.sleep(1)
        say(name, "loaded in %d s" % (time.time() - t))
    def stop(s):
        s.p.terminate()
        try: s.p.wait(60)
        except Exception: s.p.kill(); s.p.wait()
        s.f.close()
def prompts(S):   # the same construction as kldl3.py of the CUDA runs
    p = S["part"]; c = S["ncode"] * 34000 * 5; w = S["nprose"] * 34000 * 5; code = lzma.open(K + "/" + S["code_file"]).read().decode()[p * c:(p + 1) * c]; wiki = lzma.open(K + "/prose36.txt.xz").read().decode()[p * w:(p + 1) * w]
    C = http("tokenize", {"content": code})["tokens"]; Q = http("tokenize", {"content": wiki, "add_special": True})["tokens"][1:]; out = []
    for j, t in zip(S.get("pick") or range(99), S["texts"]):
        L = S["plen"] + 211 * ((j + 5 * p) % 12); src, k = (Q, j) if j < S["nprose"] else (C, j - S["nprose"]); part = src[k * 32500 + 100:k * 32500 + 100 + L]; assert len(part) == L
        q = http("detokenize", {"tokens": part})["content"] + "\n\n" + ASK[(j + p) % 4]; x = http("apply-template", {"messages": [{"role": "user", "content": q}], "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        ids = http("tokenize", {"content": x, "add_special": not x.startswith("<bos>"), "parse_special": True})["tokens"]; assert len(ids) == t["n"], "%s text %d has %d tokens, the CUDA run had %d" % (S["name"], j, len(ids), t["n"]); out.append(ids)
        if t.get("sha"): assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16] == t["sha"], "other prompt tokens"
    return out
def arm(name, model, extra, most=99):
    s = Srv(name, model, extra); R = RAW[name] = {}
    try:
        for S in SETS:
            P = prompts(S); R[S["name"]] = {}
            for j, (p, t) in enumerate(zip(P, S["texts"])):
                if j >= most: break
                row = []
                for i in range(min(NP, len(t["ans"]))):
                    q = http("completion", dict(prompt=p + t["ans"][:i], n_predict=1, temperature=0, top_k=0, seed=1, cache_prompt=True, ignore_eos=True, n_probs=40, post_sampling_probs=False)); z = q["timings"]
                    if i == 0: pps = z["prompt_per_second"]; pn = z["prompt_n"]
                    row.append([[x["id"], round(x["logprob"], 6)] for x in q["completion_probabilities"][0]["top_logprobs"]])
                R[S["name"]][j] = dict(top=row, n=len(p), pn=pn, sha=hashlib.sha256(json.dumps(p).encode()).hexdigest()[:16]); say(name, S["name"], j, "read", pn, "at %.0f tok/s," % pps, "first choice = forced answer %d of %d" % (sum(r[0][0] == y for r, y in zip(row, t["ans"])), len(row)))
                json.dump(RAW, gzip.open(O + "/ref.json.gz", "wt"))
    finally: s.stop()
say(subprocess.run("free -g; df -h '%s'; '%s'/llama-server --list-devices 2>&1 | tail -3" % (W, B), shell=True, capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=B)).stdout)
m = get("bf16"); arm("bf16", m, ["--flash-attn", "on", "-ub", "512", "-b", "2048"]); arm("bf16b", m, ["--flash-attn", "off", "-ub", "1024", "-b", "2048"], 3)
for f, _, _ in F["bf16"]: os.remove(W + "/m/" + os.path.basename(f))
arm("q4", get("q4"), ["--flash-attn", "on", "-ub", "512", "-b", "2048"]); say("REF DONE")
