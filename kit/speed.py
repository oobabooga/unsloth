"""speed.py WORK : writing speed (llama-bench, 128 tokens) of the Vulkan packages b13656-mix-4a00bd3 (A) and b13683-mix-ca6b126 (B), in turns, 4 rounds of 3 repeats per model. Noise = spread of the rounds of A."""
import glob, json, os, statistics as st, subprocess, sys, tarfile, time, urllib.request
from huggingface_hub import hf_hub_download as dl
W = os.path.abspath(sys.argv[1]); D = {}; R = {}; T0 = time.time(); say = lambda *x: print("%5.0f" % (time.time() - T0), *x, flush=True)
for k, t in (("A", "b13656-mix-4a00bd3"), ("B", "b13683-mix-ca6b126")):
    f = W + "/%s.tgz" % k; urllib.request.urlretrieve("https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-linux-x64-vulkan.tar.gz" % (t, t), f); os.makedirs(W + "/" + k, exist_ok=True); tarfile.open(f).extractall(W + "/" + k); D[k] = os.path.dirname(glob.glob(W + "/%s/**/llama-bench" % k, recursive=True)[0])
M = [("Qwen3.5-4B UD-Q4_K_XL", "unsloth/Qwen3.5-4B-GGUF", ["Qwen3.5-4B-UD-Q4_K_XL.gguf"]), ("Qwen3.5-4B BF16", "unsloth/Qwen3.5-4B-GGUF", ["Qwen3.5-4B-BF16.gguf"]), ("Qwen4 UD-Q4_K_XL", "unsloth/Qwen4-35B-A3B-GGUF", ["UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf" % i for i in (1, 2)])]
for m, repo, files in M:
    f = [dl(repo, x, local_dir=W + "/m") for x in files][0]; say(m, "ready")
    for n in range(4):
        for k in ("AB", "BA")[n % 2]:
            r = subprocess.run([D[k] + "/llama-bench", "-m", f, "-p", "0", "-n", "128", "-r", "3", "-ngl", "99", "-o", "json"], capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=D[k]))
            try: j = json.loads(r.stdout)[0]; R.setdefault(m, {}).setdefault(k, []).append(round(j["avg_ts"], 2)); say(m, k, n, j["avg_ts"], j.get("backends"), j.get("gpu_info"))
            except Exception as x: say("BAD", m, k, repr(x), r.stderr[-400:])
    q = R.get(m, {})
    if len(q) == 2: a, b = st.median(q["A"]), st.median(q["B"]); say("SPEED", m, "A", q["A"], "B", q["B"], "ratio %.4f, spread of A %.4f" % (b / a, (max(q["A"]) - min(q["A"])) / a))
say("==== SPEED OVER")
