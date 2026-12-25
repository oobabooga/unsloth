#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""fix6.py: run helpers: two published packages, x = b13656-mix-852f67f, pin = b13656-mix-4a00bd3."""
import collections, concurrent.futures as cf, glob, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = V.log; DRY = os.environ.get("DRY")
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; A, B = "b13559-mix-1d48f73", "b13656-mix-852f67f"; PK = "app-%s-linux-x64-rocm-gfx1151.tar.gz"; HF = "https://huggingface.co/unsloth/"
F = [(REL % B + PK % B, "b.tgz", "5aa63e61c34433f0e1b88c9f57748bcf8f33877193ffdd6a0574a2f33669f55f"), (REL % "b13656-mix-4a00bd3" + PK % "b13656-mix-4a00bd3", "n.tgz", "2a49f409b66e88ee2c8b34baa3213d428ed49d1d53b73187e64da2af06916f6d")]
M = {"q38": [("Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/", "Qwen3.8-27B-UD-Q4_K_XL.gguf", "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211")],
     "ink": [("Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"), ("Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/", "dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0")],
     "g26": [("gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"), ("gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")],
     "q59": [("Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/", "Qwen3.5-9B-UD-Q4_K_XL.gguf", "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293")],
     "q4": [("Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30"), ("Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/", "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")],
     "mg30": [("Muse-Glimmer-1.5-30B-GGUF/resolve/29b3d2c34632b7d5f2df1a915c00cba1657d00b2/", "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"), ("Muse-Glimmer-1.5-30B-GGUF/resolve/29b3d2c34632b7d5f2df1a915c00cba1657d00b2/", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9")]}
MODELS = os.environ.get("MODELS", "g26,ink,q38").split(","); ROUNDS = int(os.environ.get("ROUNDS", "2")); CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
void, bad, rows = [], [], []; PORT = int(os.environ.get("PORT0", "18461")); PL = json.load(open(HERE + "/plans.json")); TX = json.load(open(HERE + "/prompts.json"))["rounds"]
P = lambda *x: os.path.join(W, "m", *x)
TESTS = ()


def chat(text, n):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_p": 1, "seed": 1, "logprobs": True, "top_logprobs": 5}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800)); return dict(j["timings"], lp=[[y["token"], y["logprob"]] + [z["logprob"] for z in y["top_logprobs"]] for y in ((j["choices"][0].get("logprobs") or {}).get("content") or [])])


def start(bins, m, arm, r, trace=None):
    b = "x" if arm == "xnb" else arm; pl = PL[m]; d = bins[b]; e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(pl["env"], LD_LIBRARY_PATH=d)
    if arm == "xnb": e["LLAMA_QSA_BIT_MASK"] = "0"
    if trace: e.update(GPU_CLR_PROFILE_OUTPUT=trace, GGML_CUDA_DISABLE_GRAPHS="1")
    lf = "%s/srv_%s_%s_%s.log" % (O, m, arm, "prof%s" % r if trace else r); p = subprocess.Popen([d + "/llama-server"] + [P(x[1:]) if x[0] == "@" else x for x in pl["argv"]] + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e)
    try:
        for _ in range(900):
            if p.poll() is not None: raise RuntimeError("server exit %s: %s" % (p.poll(), open(lf, errors="replace").read()[-300:]))
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok": break
            except Exception: pass  # noqa: BLE001
            time.sleep(0.5)
        x, y = TX[r % len(TX)], TX[(r + 2) % len(TX)]; q = "\n\nRetell the end of this text in two sentences."; chat("The history of the printing press shows how a single technical change can reshape a society. Summarize this in one sentence.", 8); trace or chat(TX[(r + 1) % len(TX)]["pp8k"] + q, 4)   # the first long prompt after a start is not counted
        long = ("pp32k", "Long reading %d: two chapters follow.\n\n" % r + y["d16k"] + "\n\n" + x["d16k"] + q)
        for s, t in [("pp8k", x["pp8k"] + q)] if trace and m == "q4" else [long] if trace else [("pp8k", x["pp8k"] + "\n\nRetell this text in your own words.")] + ([("pp16k", "Reading %d: one chapter follows.\n\n" % r + TX[(r + 3) % len(TX)]["d16k"] + q)] if m == "q59" else []) + [long]:
            c = chat(t, 4 if trace else 4 if s == "pp16k" or s == "pp32k" and m != "mg30" else 256); rows.append({"m": m, "arm": arm, "round": r, "cell": s, "n": c["prompt_n"], "ms": c["prompt_ms"], "trace": bool(trace), "lp": c["lp"], "dn": c["predicted_n"], "da": c.get("draft_n_accepted") or 0, "dp": c.get("draft_n") or 0, "dms": c["predicted_ms"]}); log(m, arm, r, s, c["prompt_n"], "%.1f tok/s, writes %.1f" % (c["prompt_per_second"], c["predicted_per_second"]))
    except Exception as x:  # noqa: BLE001
        void.append("%s %s round %s: %r" % (m, arm, r, x)); log(traceback.format_exc()[-900:])
    p.terminate()
    try: p.wait(90)
    except subprocess.TimeoutExpired: p.kill(); p.wait()


def kern(tr):
    EV = re.compile(r'^\{"name":"(.*?)","ph":"X","pid":\d+,"tid":\d+,"ts":([\d.]+),"dur":([\d.]+),"args":\{"queue_id"'); d = collections.defaultdict(lambda: [0, 0.0]); fs = glob.glob(tr[:-5] + "*")
    for l in open(max(fs, key=os.path.getsize), errors="replace") if fs else []:
        q = EV.match(l)
        if q: n = re.sub(r"\(.*", "", re.sub(r"^\w+ (?=\w)", "", q[1].replace("(anonymous namespace)::", "").replace("(ggml_type)", "T").replace("static ", "")))[:130]; d[n][0] += 1; d[n][1] += float(q[3]) / 1000
    [os.remove(x) for x in fs]; return {k: [v[0], round(v[1], 1)] for k, v in d.items()}


FA = lambda n: re.sub(r"^(flash_attn_ext_f16<\d+, \d+, \d+, \d+), (false|true), (false|true), (false|true)(, (false|true))?, T(\d+), T(\d+)(, (false|true))?>?.*", lambda q: q[1] + (", bias" if q[3] == "true" else "") + (", sparse" if q[6] == "true" else "") + (", BIT MASK" if q[10] == "true" else "") + ">", n)
