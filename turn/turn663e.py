#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""turn663e.py WORK: Qwen4 a third time. Its part of the runs 51593722070 and 51603909220 was void: today against itself was 1.043x and 1.070x for "turn", from a few requests that took 3 to 33 s in place of 0.1 to 4 s, in both arms.
One build (the published source of b13656-mix-852f67f plus pin.patch, off by default), Studio's own launch, arms by environment only, 6 rounds, a fresh server per arm and round, the order rotates:
  A, A2   no switch (A2 = the same again, for the noise)      B   LLAMA_SERVER_CKPT_MIN_SPAN=64
Requests as in the runs before: new chat, later turns, the last message changed (edit), the same request again, thinking sent back, new chats with one system prompt, turns after 8K tokens, three texts of 256 tokens.
LIMITS, fixed before the run. Each request is compared with the same request of arm A in the same round; per request the MEDIAN of the 6 ratios counts, per kind their geometric mean:
  VOID   A2 / A off by more than 3% for "turn", or an arm without its line in the log
  PASS   "new", "turn", "edit", "same system" at most 0.97; "turn, thinking sent back" at most 1.04; writing, time per step, at most 1.01 plus the difference of A2 and A;
         the first 8 tokens of each reply, as long as the text before them is equal: mean KL at most 0.02 and the same top token in at least 95%
  FAIL   any failed request
After the bench, for the question whether the other text is amplified rounding (row 684, tool split.cpp): 96 short chats of 32 tokens, text of prompts.json, F16 K/V, the logits of every position against 23 tokens read in one step:
  the same again; 13 + 6 + 4 tokens (the passes of a chat); one step again with a random change of 0.000001 (and 0.0001) after layer 1.
  Rule fixed before the run: ROUNDING if the change of 0.000001 gives at least half of the KL and at least half of the other top tokens of the split; OPEN if less. It does not touch the verdict on speed.
Forecast: new 0.56, turn 0.86, edit 0.67, same system 0.63, writing 1.005, KL 0.012, top token 95.3%.
Public files only, sha256 checked, no token."""
import concurrent.futures as cf, glob, json, math, os, re, shutil, statistics as st, struct, subprocess, sys, tarfile, time, traceback, urllib.request
import xe, vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = xe.log; DRY = os.environ.get("DRY663"); PORT = 18663
ROUNDS = int(os.environ.get("ROUNDS", "6")); STUDIO = "0a895c4fbc4bb91664cb97c6c6db8849b78cbb60"; REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-852f67f/"
PKG = ("app-b13656-mix-852f67f-linux-x64-rocm-gfx1151.tar.gz", "5aa63e61c34433f0e1b88c9f57748bcf8f33877193ffdd6a0574a2f33669f55f"); SRC = ("llama.cpp-source-b13656-mix-852f67f.tar.gz", "0359c40da3178c90882190a338a4721f06010beaee6e723cf98af24d6bdba358")
ROCM = "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz"
MODELS = {"q4q4": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"}
ARMS = {"A": None, "B": "64", "A2": None}; void, bad, C, S = [], [], [], []; dl = lambda n: os.path.join(W, "dl", n); u = lambda s: {"role": "user", "content": s}; a = lambda s: {"role": "assistant", "content": s}
NEW = ["Hi", "What is the capital of Peru?", "How do I boil an egg so that the yolk stays soft?", "What does the word 'ephemeral' mean? Use it in a sentence.", "Fix this sentence: he go to school yesterday.", "Explain recursion to a ten year old in two sentences.", "Which planet has the most moons, and how many are known today?",
       "Translate 'good morning, how did you sleep' into French, Spanish and German.", "I have eggs, flour and milk. What can I cook in twenty minutes?", "What should I pack for a weekend of hiking in the rain with two children?"]
ASK = ["Can you say that in simpler words?", "Thanks. What would you change if I only had half the time and no budget for new tools?", "Please give me one concrete example with numbers, and mention the most common mistake people make.", "Why?"]
BACK = [["Why do leaves change color in autumn?", "And why are some red and others yellow?", "Do evergreen trees do this too?"], ["What is compound interest?", "Show me an example with 1000 euros at 4 percent for three years.", "And with monthly interest?"]]
SIZES = [260, 560, 1300, 1900]  # characters of the fixed replies, about 60, 130, 300 and 430 tokens


def build(bins):
    R = os.path.join(W, "rocm"); os.makedirs(R); t = time.time()
    if V.run(["tar", "xzf", dl("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    e = dict(os.environ, ROCM_PATH=R, HIP_PATH=R); D0 = os.path.join(W, "src"); tarfile.open(dl(SRC[0])).extractall(D0); D0 = os.path.join(D0, os.listdir(D0)[0]); c = R + "/lib/llvm/bin/clang"; D = os.path.join(W, "build")
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + c, "-DCMAKE_CXX_COMPILER=" + c + "++", "-DCMAKE_HIP_COMPILER=" + c + "++"]
    for n, cmd in (("patch", ["patch", "-p1", "-d", D0, "-i", HERE + "/pin.patch"]), ("cmake", ["cmake", "-S", D0, "-B", D] + fl), ("build", ["cmake", "--build", D, "--target", "ggml-hip", "llama-server", "-j", str(os.cpu_count() or 16)])):
        if V.run(cmd, O + "/%s.log" % n, env=e): void.append(n); return
    d = os.path.join(W, "bins", "k"); shutil.copytree(D + "/bin", d, symlinks=True); bins["k"] = d; C.append("- built in %.0f s" % (time.time() - t))


def chat(msgs, n):
    b = {"messages": msgs, "max_tokens": n, "temperature": 0, "seed": 1, "ignore_eos": True, "logprobs": True, "top_logprobs": 20}
    q = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}); t0 = time.time()
    d = json.load(urllib.request.urlopen(q, timeout=900)); c = d["choices"][0]; t = d["timings"]; lp = ((c.get("logprobs") or {}).get("content") or [])[:8]
    return {"ms": t["prompt_ms"], "n_read": t["prompt_n"], "n_cached": t.get("cache_n"), "n_gen": t.get("predicted_n"), "pms": t.get("predicted_ms"), "draft_n": t.get("draft_n") or 0, "draft_acc": t.get("draft_n_accepted") or 0, "dec": t.get("predicted_per_second"), "wall": time.time() - t0, "lp": [{"t": str(p.get("id", p["token"])), "p": {str(x.get("id", x["token"])): x["logprob"] for x in p.get("top_logprobs") or []}} for p in lp], "text": c["message"].get("content") or "", "think": c["message"].get("reasoning_content") or ""}


def session(m, arm, r, exe, argv, env0):
    TX = json.load(open(HERE + "/prompts.json"))["rounds"]; lf = "%s/srv_%s_%s_r%d.log" % (O, m, arm, r); X = {"model": m, "arm": arm, "round": r, "err": "", "cells": []}; env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}; env.update(env0)
    if ARMS[arm]: env["LLAMA_SERVER_CKPT_MIN_SPAN"] = ARMS[arm]
    def cell(kind, name, msgs, n=8): v = chat(msgs, n); v.update(kind=kind, cell=name); X["cells"].append(v); return v
    text = lambda i, n: TX[(r + i) % len(TX)]["d16k"][1500 + 2500 * i:][:n].rsplit(" ", 1)[0]
    with open(lf, "w") as f:
        p = subprocess.Popen([exe, "-m", os.path.join(W, "m", m, MODELS[m]), "--host", "127.0.0.1", "--port", str(PORT)] + argv, stdout=f, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(1200):
                if p.poll() is not None: raise RuntimeError("server ended, rc %s" % p.returncode)
                try:
                    if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2))["status"] == "ok": break
                except Exception: time.sleep(0.5)
            else: raise RuntimeError("no start")
            chat([u("[warm] Explain how a hash table finds a value.")], 48); chat([u(TX[0]["pp8k"][:6000])], 2); h = [u("[warm] Name a color.")]; chat(h, 4); chat(h + [a("Blue is a color that many people like. " * 9), u("Name one more, please, and say why.")], 4)
            for i, s in enumerate(NEW): cell("new", "n%d" % i, [u(s)])
            for c in range(3):
                h = [u("Chat %d. %s" % (r * 3 + c, NEW[5 + c]))]; cell("new", "c%d_0" % c, h)
                for k in range(4): h = h + [a(text(c * 4 + k, SIZES[(k + c) % 4])), u(ASK[(k + c) % 4])]; cell("turn", "c%d_%d" % (c, k + 1), h)
                e = h[:-1] + [u("Sorry, I meant something else: " + ASK[(c + 1) % 4])]; cell("edit", "e%d" % c, e); cell("again", "g%d" % c, e)
            for c, qs in enumerate(BACK):
                h = []
                for k, s in enumerate(qs):
                    h.append(u(s)); v = cell("turn, thinking sent back" if k else "new", "b%d_%d" % (c, k), h, 160); y = a(v["text"] or "ok")
                    if v["think"]: y["reasoning_content"] = v["think"]
                    h.append(y)
            sy = {"role": "system", "content": "You are a careful assistant of round %d. Follow the house rules below.\n%s" % (r, text(9, 1300))}
            for i in range(5): cell("same system" if i else "first with this system", "s%d" % i, [sy, u(NEW[i])])
            h = [u("Read this first.\n\n" + TX[r % len(TX)]["pp8k"]), a(text(2, 560)), u(ASK[0])]; cell("8K prompt", "l0", h, 2)
            for k in range(3): h = h + [a(text(3 + k, SIZES[k + 1])), u(ASK[k])]; cell("turn, long chat", "l%d" % (k + 1), h)
            [cell("write", "w%d" % i, [u(s)], 256) for i, s in enumerate(("Write a long story about a lighthouse keeper who finds a map.", "Explain step by step how a refrigerator works, with every part.", "Write a Python class for a bank account with deposits, withdrawals and a history, and explain it."))]
            if arm == "A" and not r:
                try:
                    b = {"content": "\n\n".join(TX[i]["d16k"][:14000] for i in range(len(TX)))}; q = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/tokenize" % PORT, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"}), timeout=60))["tokens"]
                    open(os.path.join(W, "ids.bin"), "wb").write(b"_tokens_" + bytes(12) + struct.pack("<%di" % len(q), *q))
                except Exception as z: C.append("- no token list for the noise control: %r" % z)
        except Exception as z: X["err"] = repr(z)[:300]
        finally:
            p.terminate()
            try: p.wait(60)
            except Exception: p.kill()
    L = open(lf, errors="replace").read(); X["line"] = "LLAMA_SERVER_CKPT_MIN_SPAN = %s" % ARMS[arm].split(",")[0] in L if ARMS[arm] else "LLAMA_SERVER_CKPT_MIN_SPAN" not in L; X["skips"] = L.count("no checkpoint cut at"); json.dump(X, open("%s/%s_%s_r%d.json" % (O, m, arm, r), "w"), indent=1)
    k = lambda x: round(st.median([c["ms"] for c in X["cells"] if c["kind"] == x] or [0])); log(m, arm, r, "turn", k("turn"), "new", k("new"), "edit", k("edit"), "skips logged", X["skips"], X["err"]); return X


def judge(D):
    gm = lambda v: st.geometric_mean(v) if v else float("nan")
    for m in MODELS:
        if (m, "A", 0) not in D: continue
        err = ["%s r%d: %s" % (k[1], k[2], x["err"]) for k, x in D.items() if k[0] == m and x["err"]]; bad.extend(m + " " + e for e in err); void.extend("%s %s: no line of the switch" % (m, k[1]) for k, x in D.items() if k[0] == m and not x["line"])
        kinds = list(dict.fromkeys(c["kind"] for c in D[(m, "A", 0)]["cells"])); R = {}; S.extend(["", "## %s" % MODELS[m], "", "| prompt time, median ms (against A) | tokens read, A | A | A2 | B = 64 |", "|---|---|---|---|---|"])
        for k in kinds:
            row = []
            for arm in ("A", "A2", "B"):
                q = [(x, y) for (n, b, r), s in D.items() if n == m and b == arm and (m, "A", r) in D for x, y in zip(s["cells"], D[(m, "A", r)]["cells"]) if x["cell"] == y["cell"] and x["kind"] == k]; f = "dec" if k == "write" else "ms"
                if not q: row.append("-"); continue
                R[(arm, k)] = gm([st.median(x[f] / y[f] for x, y in q if x["cell"] == c) for c in dict.fromkeys(x["cell"] for x, _ in q)]); row.append("%.1f%s" % (st.median(x[f] for x, _ in q), "" if arm == "A" else " (%.3fx)" % R[(arm, k)]))
            S.append("| %s | %s | %s |" % (k + (", tok/s" if k == "write" else ""), round(st.median(c["n_read"] for (n, b, r), s in D.items() if n == m and b == "A" for c in s["cells"] if c["kind"] == k)), " | ".join(row)))
        for arm in ("A2", "B"):
            kl, top = [], []
            for (n, b, r), s in D.items():
                if n != m or b != arm or (m, "A", r) not in D: continue
                for x, y in zip(s["cells"], D[(m, "A", r)]["cells"]):
                    if x["cell"] != y["cell"] or x["kind"] == "turn, thinking sent back" or not x["lp"] or not y["lp"]: continue
                    for a1, b1 in zip(x["lp"], y["lp"]):
                        p, q = a1["p"], b1["p"]
                        if not p or not q: break
                        if max(q.values()) < -0.001: kl.append(sum(math.exp(q[i]) * (q[i] - p[i]) for i in p.keys() & q.keys())); top.append(max(p, key=p.get) == max(q, key=q.get))
                        if a1["t"] != b1["t"]: break
            R[(arm, "kl")] = st.mean(kl) if kl else 9; R[(arm, "top")] = st.mean(top) if top else 0; S.append("- %s against A, %d of the first 8 tokens with a real choice (top token below 99.9%%): mean KL %.5f, same top token %.1f%%" % (arm, len(kl), R[(arm, "kl")], 100 * R[(arm, "top")]))
        noisy = abs(R.get(("A2", "turn"), 9) - 1) > 0.03; S.append("- judged by judge_b5.py; today against itself for turns %.3f" % R.get(("A2", "turn"), 9))
        if noisy: void.append(m + ": A2 / A for turns %.3f" % R.get(("A2", "turn"), 9))


def main():
    xe.load_shas(); os.makedirs(O, exist_ok=True); [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("dl", "bins")]; bins = {}; mj, _ = xe.model_jobs(W, list(MODELS), False)
    with cf.ThreadPoolExecutor(6) as ex:
        F = [ex.submit(V.fetch, REL + n, dl(n), s) for n, s in (PKG, SRC)] + [ex.submit(V.fetch, ROCM, dl("rocm.tgz"), None)]; M = [ex.submit(xe.fetch, *j) for j in mj]; cap = ex.submit(xe.capture_python, W, O)
        if not all(f.result()[0] for f in F): void.append("download"); return
        [log(f.result()) for f in M]; py, gpu = cap.result()
    bins["u"] = xe.unpack(dl(PKG[0]), os.path.join(W, "bins", "u"))
    if not xe.has_gpu(xe.probe("u", bins["u"], O)): void.append("the package sees no GPU"); return
    build(bins)
    if "k" not in bins: return
    src = os.path.join(W, "unsloth"); subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800); subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO], check=True, timeout=600); D = {}
    for m, name in MODELS.items():
        mp = os.path.join(W, "m", m, name); j = os.path.join(O, "studio_plan_%s.json" % m); e = xe.env_for(bins["u"]); e["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"), "--fakebin", os.path.join(bins["u"], "llama-server"), "--model", mp, "--ctx", "0", "--spec", "auto", "--label", m, "--out-json", j], capture_output=True, text=True, env=e, timeout=900, errors="replace")
        open(O + "/studio_plan_%s.log" % m, "w").write(r.stdout + r.stderr); rj = json.load(open(j)) if r.returncode == 0 and os.path.exists(j) else {}
        if not rj.get("argv"): void.append(m + ": no Studio launch"); continue
        argv = xe.clean(rj["argv"], os.path.dirname(mp)); env = {k: v for k, v in (rj.get("env_added") or {}).items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_"))}; env["LD_LIBRARY_PATH"] = bins["k"] + ":" + bins["u"]
        C.append("- %s, Studio %s (ROCm torch sees the GPU: %s) plans: `%s`, environment %s" % (m, STUDIO[:9], gpu, " ".join(x if "/" not in x else os.path.basename(x) for x in argv), {k: v for k, v in env.items() if k != "LD_LIBRARY_PATH"}))
        for r in range(ROUNDS):
            names = list(ARMS); names = names[r % 3:] + names[:r % 3]
            for arm in names: D[(m, arm, r)] = session(m, arm, r, os.path.join(bins["k"], "llama-server"), argv, env)
        flush()
    judge(D); flush(); noise(bins, env)


def noise(bins, env):
    try:
        S = os.path.dirname(os.path.dirname(glob.glob(os.path.join(W, "src") + "/*/include/llama.h")[0])); d = bins["k"]; R = glob.glob(os.path.join(W, "rocm") + "/**/lib/llvm/bin/clang++", recursive=True)[0]; ex = os.path.join(d, "split"); n = 3072
        lib = [sorted(glob.glob(d + "/" + x + ".so*"))[0] for x in ("libllama", "libggml", "libggml-base")]
        c = subprocess.run([R, "-std=c++17", "-O2", "-w", "-I" + S + "/include", "-I" + S + "/ggml/include", HERE + "/split.cpp", "-o", ex] + lib + ["-Wl,-rpath,$ORIGIN", "-Wl,--allow-shlib-undefined"], capture_output=True, text=True)
        if c.returncode: open(O + "/split_cc.log", "w").write(c.stderr); C.append("- noise control: split.cpp did not compile"); return
        a = lambda x, k, e: "%s:%d:1024:f16:1:%g:8:0" % (x, k, e); e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}; e.update(env); e["NGL"] = "99"
        p = subprocess.run([ex, os.path.join(W, "m", "q4q4", MODELS["q4q4"]), os.path.join(W, "ids.bin"), "0", str(n), "1", a("one", -100, 0), a("again", -100, 0), a("split", -101, 0), a("n1e-6", -100, 1e-6), a("n1e-4", -100, 1e-4)], capture_output=True, text=True, env=e, timeout=1200, errors="replace")
        t = p.stdout; open(O + "/split.log", "w").write(t + "\n--- stderr\n" + p.stderr[-60000:]); G = {m[0]: (float(m[1]), float(m[2])) for m in re.findall(r"ARM (\S+) .*?\n(?:    pos .*\n)*?    pos +0-%d +KL mean (\S+) .*?other top token +(\S+)%%" % n, t)}
        C.append("- noise control, rc %d, layers on the GPU: %s: %s" % (p.returncode, (re.findall(r"offloaded \d+/\d+ layers", t + p.stderr) or ["?"])[0], "; ".join("%s KL %.2e, other top token %.1f%%" % (k, *v) for k, v in G.items())))
        if {"again", "split", "n1e-6"} <= set(G): C.append("- **noise control: %s**" % ("VOID, the same split does not repeat" if G["again"][0] > 1e-9 else "ROUNDING" if G["n1e-6"][0] >= 0.5 * G["split"][0] and G["n1e-6"][1] >= 0.5 * G["split"][1] else "OPEN"))
    except Exception as z: C.append("- noise control stopped: %r" % z)
    flush()


def flush():
    open(O + "/CHECKS.md", "w").write("\n".join(["# Chat turns with fewer checkpoint passes on gfx1151: checks", "void: %s" % void, "failed: %s" % bad, ""] + C) + "\n")
    if S: open(O + "/SPEEDS.md", "w").write("\n".join(["# Wait for the first token on one gfx1151 machine, one job, %d rounds" % ROUNDS, "void: %s" % void, "failed: %s" % bad] + S) + "\n")


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-700:])
    finally: flush(); print(open(O + "/CHECKS.md").read(), flush=True)
