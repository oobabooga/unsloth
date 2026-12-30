"""studio_run.py BIN MODEL MMPROJ OUT: Qwen4 as Studio launches it on Strix Halo (Vulkan, 4 chats, MTP drafter, 1,048,576 context), today against LLAMA_QSA_ALLFIT_BYPASS=0, fresh server per arm and round."""
import json, os, socket, subprocess, sys, time, urllib.request
B, M, MM, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True); R = {}
W = "The keeper of lighthouse %d wrote down wind %d and tide %d before the evening boat left for island %d. "
ARGV = "--parallel 4 --flash-attn on --no-context-shift -c 1048576 --ubatch-size 1024 --cache-ram 27980 -ngl -1 --fit off --metrics --kv-unified --jinja --verbosity 4 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic --reasoning on --ctx-checkpoints 25 --device Vulkan0".split()
def go(tag, e, rnd):
    with socket.socket() as x: x.bind(("127.0.0.1", 0)); port = x.getsockname()[1]
    lp = "%s/%s_%d.log" % (O, tag.replace(" ", "_"), rnd); env = {**{k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}, "LD_LIBRARY_PATH": B, **e}
    p = subprocess.Popen([B + "/llama-server", "-m", M, "--mmproj", MM, *ARGV, "--host", "127.0.0.1", "--port", str(port)], stdout=open(lp, "wb"), stderr=subprocess.STDOUT, env=env, cwd=B)
    def http(path, b=None, t=1200): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), None if b is None else json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=t))
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None or time.time() - t0 > 600: print("STUDIO no start", tag, open(lp, errors="replace").read()[-400:], flush=True); return
            try: http("/health", t=3); break
            except Exception: time.sleep(0.5)
        http("/completion", dict(prompt="Hello", n_predict=8, temperature=0)); line = []
        for n in (100, 1500, 8000, 32000):
            ids = http("/tokenize", dict(content=("Report %d. " % n) + "".join(W % (i, i * 7 % 97, i * 13 % 89, i % 31) for i in range(n // 20 + 2))))["tokens"][:n]
            t = http("/completion", dict(prompt=ids, n_predict=256, temperature=0, seed=1, cache_prompt=False, ignore_eos=True))["timings"]
            R.setdefault(n, {}).setdefault(tag, []).append((t["prompt_per_second"], t["predicted_per_second"], t.get("draft_n_accepted", 0) / max(t.get("draft_n", 0), 1))); line.append("%d: %.1f / %.2f (accepted %.2f)" % (n, *R[n][tag][-1]))
        print("STUDIO round %d %-12s prompt t/s / writing t/s | %s" % (rnd, tag, " | ".join(line)), flush=True)
    except Exception as x: print("STUDIO FAILED", tag, repr(x)[:300], flush=True)
    finally:
        p.terminate()
        try: p.wait(60)
        except Exception: p.kill(); p.wait()
A = [("today", {}), ("switch", {"LLAMA_QSA_ALLFIT_BYPASS": "0"}), ("today again", {})]
for rnd in range(1, 5):
    for tag, e in A[(rnd - 1) % 3:] + A[:(rnd - 1) % 3]: go(tag, e, rnd)
med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
for n, d in R.items():
    b = [med([x[i] for x in d["today"]]) for i in (0, 1)]
    for tag, v in d.items(): print("STUDIOSUM %5d tokens %-12s prompt %.1f (%.3fx, %.1f to %.1f) writing %.2f (%.3fx, %.2f to %.2f) rounds %d" % (n, tag, med([x[0] for x in v]), med([x[0] for x in v]) / b[0], min(x[0] for x in v), max(x[0] for x in v), med([x[1] for x in v]), med([x[1] for x in v]) / b[1], min(x[1] for x in v), max(x[1] for x in v), len(v)), flush=True)
print("STUDIO OVER", flush=True)
