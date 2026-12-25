"""g4own.py WORK : accuracy of Gemma-4-26B-A4B UD-Q4_K_XL on gfx1151 on chats in its own format: 6 histories of 32,768 tokens that hold the model's own replies (written earlier by a public package). Scored: the reply tokens among the last 4,352 (4,096 as prompt, 256 one by one).
Reference = the CPU with the same file. Arms: Vulkan and ROCm of the public packages b13656-mix-4a00bd3 (A) and b13683-mix-ca6b126 (B); control = A with another micro-batch.
LIMITS, fixed before the run: B's mean and median KL at most 1.10 times those of A or not above the control; top-1 agreement at most 0.2 points lower. Vulkan is as good as ROCm when its mean KL is at most 1.5 times that of ROCm. Otherwise the numbers are named."""
import glob, json, os, statistics as st, subprocess, sys, tarfile, time, urllib.request
from huggingface_hub import hf_hub_download as dl
W = os.path.abspath(sys.argv[1]); H = os.path.dirname(os.path.abspath(__file__)); O = W + "/acc"; os.makedirs(O, exist_ok=True); T0 = time.time(); say = lambda *x: print("%5.0f" % (time.time() - T0), *x, flush=True); TAG = {"A": "b13656-mix-4a00bd3", "B": "b13683-mix-ca6b126"}; REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; B = {}; NP, ND, T = 4096, 256, 32768
def get(u, d): f = W + "/x.tgz"; urllib.request.urlretrieve(u, f); os.makedirs(d, exist_ok=True); tarfile.open(f).extractall(d); os.remove(f)
for k, t in TAG.items():
    get((REL + "llama.cpp-source-%s.tar.gz") % (t, t), W + "/src" + k); S = glob.glob(W + "/src" + k + "/*/include/llama.h")[0][:-16]
    for g, n in (("vk", "vulkan"), ("ro", "rocm-gfx1151")):
        d = W + "/" + g + k; get((REL + "app-%s-linux-x64-%s.tar.gz") % (t, t, n), d); d = B[g + k] = os.path.dirname(glob.glob(d + "/**/llama-server", recursive=True)[0])
        r = subprocess.run(["g++", "-O2", "-std=c++17", H + "/klm.cpp", "-I" + S + "/include", "-I" + S + "/ggml/include", "-L" + d, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-Wl,-rpath-link," + d, "-Wl,--allow-shlib-undefined", "-o", d + "/klm"], capture_output=True, text=True); assert r.returncode == 0, r.stderr[-1500:]
M = dl("unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", local_dir=W + "/m"); say("ready"); X = {}; HIP = {"GGML_CUDA_INPUT_BATCH": "1", "GGML_CUDA_MOE_SCALE_REDUCE": "1", "GGML_HIP_MMVQ_MULTI": "1", "GGML_HIP_MMVQ_DENSE_UNROLL": "8"}
ARMS = [("vkA", "vkA", 512), ("vkB", "vkB", 512), ("vkA_ub1024", "vkA", 1024), ("roA", "roA", 1120), ("roB", "roB", 1120), ("roA_ub512", "roA", 512)]
def go(b, mode, plan, ref, ub, tag, cpu=False):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(LD_LIBRARY_PATH=B[b], KLM_TH="16", KLM_NP=str(NP), KLM_ND=str(ND)); cpu and e.update(KLM_CPU="1"); b.startswith("ro") and e.update(HIP); t = time.time()
    r = subprocess.run([B[b] + "/klm", mode, M, plan, ref, "1", str(ub), tag], capture_output=True, text=True, errors="replace", env=e, timeout=2400); say(tag, os.path.basename(plan), "rc", r.returncode, "%.0f s" % (time.time() - t), [l[:200] for l in r.stderr.splitlines() if "KLM" in l or "buffer size" in l][:3]); assert r.returncode == 0 and "DONE" in r.stdout, r.stderr[-900:]; return r.stdout
for n in range(6):
    if time.time() - T0 > 140 * 60: say("no time left"); break
    plan = W + "/h%02d.plan" % n; open(plan, "w").write("%d %s/h/h%02d.ids 1\n" % (T, H, n)); mark = open(H + "/h/h%02d.mark" % n).read(); ref = W + "/ref.bin"; go("vkA", "ref", plan, ref, 512, "cpu", True)
    for a, b, u in ARMS:
        for l in go(b, "arm", plan, ref, u, a).splitlines():
            q = l.split()
            if len(q) == 11 and q[0] == "P" and int(q[6]) + 1 < T and mark[int(q[6]) + 1] == "1": X.setdefault(a, []).append((n, int(q[5]), int(q[6]), float(q[7]), int(q[8]), float(q[10])))
    os.remove(ref); json.dump(X, open(O + "/g4own.json", "w"))
R = {a: {"n": len(v), "mean": st.mean(x[3] for x in v), "median": st.median(x[3] for x in v), "top1": 100 * st.mean(x[4] for x in v), "one": st.mean([x[3] for x in v if x[1] == 1] or [0]), "per": [round(st.mean([x[3] for x in v if x[0] == n] or [0]), 5) for n in range(6)]} for a, v in X.items()}
for a, r in R.items(): say("G4OWN %-10s tokens %d | mean KL %.6f, median %.6f, top-1 %.3f%% | one by one %.6f | per history %s" % (a, r["n"], r["mean"], r["median"], r["top1"], r["one"], r["per"]))
for g, c in (("vk", "vkA_ub1024"), ("ro", "roA_ub512")):
    A, Bb, C = R[g + "A"], R[g + "B"], R[c]; ok = {k: Bb[k] <= 1.10 * A[k] or Bb[k] <= max(A[k], C[k]) for k in ("mean", "median")}; ok["top1"] = Bb["top1"] >= A["top1"] - .2; say("VERDICT G4OWN", g, "PASS" if all(ok.values()) else "NOT PASSED", ok)
say("VERDICT G4OWN Vulkan against ROCm: %.3f times its mean KL ->" % (R["vkA"]["mean"] / R["roA"]["mean"]), "AS GOOD" if R["vkA"]["mean"] <= 1.5 * R["roA"]["mean"] else "WORSE"); say("==== ACC OVER")
