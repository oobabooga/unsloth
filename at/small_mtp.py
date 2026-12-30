# SPDX-License-Identifier: AGPL-3.0-only
# MTP of models below 3B on gfx1151 with 1 and 4 chats: public llama-server release (ROCm, Vulkan), public GGUFs
import subprocess, os, time, json, glob, re, urllib.request, statistics as st, threading
R = os.environ.get("AMD_CI_WORK", "/tmp") + "/r1252"; os.makedirs(R, exist_ok=True); pass
def sh(c): return subprocess.run(["bash", "-c", c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace").stdout
print(sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; nproc; lscpu | grep 'Model name'"), flush=True)
T = "https://github.com/unslothai/llama.cpp/releases/download/b13729-mix-8561dd4/app-b13729-mix-8561dd4-linux-x64-"
RR = R + "/rocm"; print("ROCm", sh(f"mkdir -p {RR}; curl -sfL --retry 3 https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz | tar -xzf - -C {RR} --strip-components=1; ls {RR}/lib | wc -l").strip(), "files", flush=True)
LIB = lambda q: ":".join([os.path.dirname(q), RR + "/lib", RR + "/lib64", RR + "/lib/llvm/lib", RR + "/lib/rocm_sysdeps/lib", os.environ.get("LD_LIBRARY_PATH", "")])
BK = {}
for a in ("rocm-gfx1151", "vulkan"):
    print(a, sh(f"mkdir -p {R}/{a}; cd {R}/{a}; curl -sfL --retry 5 {T}{a}.tar.gz | tar xz; find . -name llama-server")[-300:], flush=True)
    g = glob.glob(f"{R}/{a}/**/llama-server", recursive=True)
    if g: BK[a] = g[0]; print(sh(f"LD_LIBRARY_PATH={LIB(g[0])} {g[0]} --list-devices 2>&1 | tail -5"), flush=True)
MS = {}
for n, r, f in (("2B Q4", "Qwen3.5-2B-MTP-GGUF", "Qwen3.5-2B-UD-Q4_K_XL.gguf"), ("0.8B Q4", "Qwen3.5-0.8B-MTP-GGUF", "Qwen3.5-0.8B-UD-Q4_K_XL.gguf"), ("0.8B Q8", "Qwen3.5-0.8B-MTP-GGUF", "Qwen3.5-0.8B-Q8_0.gguf")):
    print(n, sh(f"curl -sfL --retry 8 -o {R}/{f} https://huggingface.co/unsloth/{r}/resolve/main/{f}; stat -c %s {R}/{f}").strip(), flush=True); MS[n] = f"{R}/{f}"
NG = "--spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64"
ARMS = {"ngram": NG, "mtp": "--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-sampling probabilistic", "ngram'": NG}
PR = ["Write a Python class for a bank account with deposit, withdraw and a transaction history, with docstrings.", "Write a short story about a lighthouse keeper who finds a message in a bottle.", "Explain how a refrigerator works, step by step, for a school class.", "Give me ten ideas for a birthday party for a seven year old, with a sentence for each."]
E = dict(os.environ, LLAMA_DEV_TOPK_NUCLEUS="1", LLAMA_Q35_ORDER="1", LLAMA_MTP_DRAFT_HEAD_VIEW="1", LLAMA_SERVER_LM_TAIL_MERGE="1", LLAMA_SERVER_PROMPT_SHARE="25")
def ask(p, seed, n): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18090/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": p}], "max_tokens": n, "temperature": 0.7, "seed": seed, "ignore_eos": True, "cache_prompt": False}).encode(), {"Content-Type": "application/json"}), timeout=900).read())
for where, ngl, n, rounds in [(b, 99, 300, 4) for b in BK]:
    SRV = BK[where]; E["LD_LIBRARY_PATH"] = LIB(SRV)
    for name, path in MS.items():
        res = {}
        for rnd in range(rounds):
            for arm in (list(ARMS) if rnd % 2 == 0 else list(ARMS)[::-1]):
                e = dict(E); log = open(R + "/log", "w"); p = subprocess.Popen([SRV, "-m", path, *f"--port 18090 --parallel 4 --flash-attn on --no-context-shift -c 8192 --gpu-layers {ngl} --fit off --kv-unified --jinja --reasoning off --load-mode none --verbosity 4 {ARMS[arm]}".split()], env=e, stdout=log, stderr=log)
                ok = False; t0 = time.time()
                while time.time() - t0 < 240 and p.poll() is None and not ok:
                    try: ok = urllib.request.urlopen("http://127.0.0.1:18090/health", timeout=3).status == 200
                    except Exception: time.sleep(0.5)
                dev = re.findall(r"(?:ROCm|Vulkan)0 +model buffer size *= *[\d.]+", open(R + "/log", errors="replace").read())
                if rnd == 0: print("DEVICE", where, name, arm, dev[:1], flush=True)
                if ok and not dev: print("NO GPU BUFFER", where, open(R + "/log", errors="replace").read()[-1500:], flush=True); p.kill(); p.wait(); continue
                if not ok: print("B1252", where, name, arm, "NOT READY", open(R + "/log", errors="replace").read()[-500:], flush=True); p.kill(); p.wait(); continue
                ask("Say hello.", 1, 16)
                one = [ask(q, 7 + rnd, n)["timings"]["predicted_per_second"] for q in PR]; out = [None] * 4
                def go(i): out[i] = ask(PR[i], 70 + rnd, n)
                th = [threading.Thread(target=go, args=(i,)) for i in range(4)]; t0 = time.time(); [x.start() for x in th]; [x.join() for x in th]; w = time.time() - t0
                res.setdefault((1, arm), []).append(st.median(one)); res.setdefault((4, arm), []).append(sum(o["usage"]["completion_tokens"] for o in out) / w); p.kill(); p.wait(); time.sleep(1)
        for c in (1, 4):
            for arm in ARMS:
                x, b = res.get((c, arm)), res.get((c, "ngram"))
                if x: print("B1252", where, name, "chats", c, "%-6s" % arm, "%.1f tok/s in all" % st.median(x), "| to ngram %.3f (%.3f to %.3f)" % (st.median(i / j for i, j in zip(x, b)), min(i / j for i, j in zip(x, b)), max(i / j for i, j in zip(x, b))), flush=True)
print("B1252 DONE", flush=True)
