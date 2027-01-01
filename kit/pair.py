import json, os, subprocess, sys, time, urllib.request
F, M = os.environ["F8"], os.environ["MD"] + "/e2b"
T = json.load(open(F + "/kit/texts.json"))
ENV = {"LLAMA_GRAMMAR_INDEX": "1", "LLAMA_GRAMMAR_TILES": "1", "GGML_HIP_FA_WMMA_512": "1", "LLAMA_SERVER_PROMPT_SHARE": "25", "ROCR_VISIBLE_DEVICES": "0"}
ARGS = ["-m", M + "/gemma-4-E2B-it-UD-Q4_K_XL.gguf", "--host", "127.0.0.1", "--port", "18431"] + "--parallel 4 --flash-attn on --no-context-shift -c 131072 --video-fps 1 --video-timestamp-interval 2000 -ngl -1 --fit off --metrics --kv-unified --jinja --verbosity 4 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 4 --reasoning on --load-mode none --threads 16".split() + ["--model-draft", M + "/mtp-gemma-4-E2B-it.gguf", "--chat-template-kwargs", '{"preserve_thinking": false}']
out = open(F + "/out/pair.jsonl", "w"); bad = 0
def ask(text, n=2):
    b = {"messages": [{"role": "user", "content": text + "\n\nReply with one word."}], "max_tokens": n, "temperature": 0}
    t = time.time(); r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18431/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
    return {"wall": round(time.time() - t, 4), "tim": r.get("timings"), "text": r["choices"][0]["message"].get("content")}
for k, a in enumerate("old new new old old new".split()):
    B = F + "/bins/" + a; log = open(F + "/out/srv_%d_%s.log" % (k, a), "w")
    p = subprocess.Popen([B + "/llama-server"] + ARGS, env=dict(os.environ, LD_LIBRARY_PATH=B, **ENV), stdout=log, stderr=subprocess.STDOUT); ok = False; t = time.time()
    while time.time() - t < 300 and p.poll() is None and not ok:
        try: ok = urllib.request.urlopen("http://127.0.0.1:18431/health", timeout=2).status == 200
        except OSError: time.sleep(.3)
    try:
        if not ok: raise RuntimeError("no server")
        ask("Say hello.")
        for i in (0, 1, 2, 3): x = ask(T[i]); x.update(start=k, arm=a, no=i, timed=i > 0); out.write(json.dumps(x) + "\n"); out.flush()
    except Exception as e: bad += 1; out.write(json.dumps({"start": k, "arm": a, "error": repr(e)[:300]}) + "\n"); out.flush()
    p.terminate()
    try: p.wait(40)
    except subprocess.TimeoutExpired: p.kill()
    time.sleep(3)
open(F + "/out/rc", "w").write(str(bad)); print("starts without a result:", bad)
