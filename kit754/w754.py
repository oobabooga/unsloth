#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""w754.py WORK SET [ROUNDS]: the AMD prompt kernels of the public package, off / on / off, on Strix Halo (gfx1151) under Windows or Linux.
SET a = Qwen4-35B-A3B + Inkling-2-Mini, SET b = Qwen3.6-35B-A3B + LFM2.5-24B-A2B + Gemma-4-26B (row 372). Rules: LIMITS.txt, written before the run.
Public files only, sha256 checked, no token. Result: WORK/out/SUMMARY.md with one line VERDICT754 per model, rows.json, server logs.
w754.py selftest = made-up results against the judge, no download, no card."""
import concurrent.futures as cf, hashlib, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request, zipfile

TAG = os.environ.get("TAG754", "b13683-mix-ca6b126"); WIN = os.name == "nt"; EXE = ".exe" if WIN else ""; PORT = 18471; T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__)); REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"
PK = "app-%s-windows-x64-rocm-gfx1151.zip" if WIN else "app-%s-linux-x64-rocm-gfx1151.tar.gz"; UA = {"User-Agent": "bench-fetch/1.0"}
HF = "https://huggingface.co/%s/resolve/%s/%s"
COMMON = ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "--video-fps", "1", "--video-timestamp-interval", "2000", "-ngl", "-1", "--fit", "off", "--metrics",
          "--kv-unified", "--jinja", "--verbosity", "4", "--threads", "16"]
Q4 = ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"); INK = ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1")
GEM = ("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841")
EXPERTS, DELTA, FP32, INDEXER = "fused fp16 expert kernels on", "gated delta net prompts in chunks", "fp32 matrices up to 1,024 rows", "indexer scores of prompts"
UPMIX, REL128, ROUTED = "gate projection and read of the prompt", "head-128 prompt attention with a relative bias", "fp16 WMMA for the routed"
on = lambda *n: {k: "1" for k in n}
# The command lines are Studio's plans for this chip (table golden.txt of 12-25, cells rocm-win / rocm-linux gfx1151_torch; Inkling 2 = the plan made on the runner itself on 12-25).
MODELS = {
    "qwen4": dict(files=[(*Q4, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
                         (*Q4, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")],
                  argv=["-c", "262144", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-sampling", "probabilistic", "--reasoning", "on",
                        "--chat-template-kwargs", '{"preserve_thinking": false}', "--ctx-checkpoints", "25"],
                  env=on("GGML_CUDA_MOE_REDUCE_COL_GRID", "GGML_HIP_HC_PROMPT_FUSE"),
                  on=on("GGML_HIP_PROMPT_GFX11", "GGML_HIP_MOE_FFN_WMMA", "GGML_HIP_GDN_CHUNK16", "GGML_HIP_LI_WMMA", "GGML_HIP_MM_F32_WMMA", "GGML_HIP_HC_UPMIX", "GGML_HIP_FA_256_GROUP"),
                  lines=[EXPERTS, DELTA, FP32, INDEXER, UPMIX], gain=1.05),
    "inkling2": dict(files=[(*INK, "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"),
                            (*INK, "dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0")],
                     argv=["-c", "1048576", "--ubatch-size", "1024", "--model-draft", "@dspark-Inkling-2-Mini-Q8_0.gguf", "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
                           "--spec-draft-n-ubatch", "64", "--ctx-checkpoints", "9", "--chat-template-kwargs", '{"reasoning_effort": "high"}'],
                     env={"LLAMA_SERVER_CKPT_MIN_SPAN": "64"},
                     on=on("GGML_HIP_PROMPT_GFX11", "GGML_HIP_FA_128_BANDED", "GGML_HIP_MOE_FFN_SITU", "GGML_HIP_MM_F32_WMMA", "LLAMA_INKLING_BANDED_CAUSAL_SEQS"),
                     lines=[EXPERTS, FP32, REL128], gain=1.05),
    "qwen36": dict(files=[("unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d", "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1")],
                   argv=["-c", "262144", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-sampling", "probabilistic", "--reasoning", "on",
                         "--chat-template-kwargs", '{"preserve_thinking": false}', "--ctx-checkpoints", "25", "--load-mode", "none"],
                   env={}, on=on("GGML_HIP_PROMPT_GFX11", "GGML_HIP_MOE_FFN_WMMA", "GGML_HIP_GDN_CHUNK16", "GGML_HIP_MM_F32_WMMA", "GGML_HIP_FA_256_GROUP"),
                   lines=[EXPERTS, DELTA, FP32, "grouped head-256 prompt attention"], gain=1.05),
    "lfm25": dict(files=[("unsloth/LFM2.5-24B-A2B-GGUF", "aacc77834f6aa568c93b4dbd6d295059736be98c", "LFM2.5-24B-A2B-UD-Q4_K_XL.gguf", "a235d23638cc5549cb1ff61da7522c8a7e97f056f27093462a1e56f35aba91d8")],
                  argv=["-c", "131072", "--spec-default", "--load-mode", "none"], env={}, on=on("GGML_HIP_PROMPT_GFX11", "GGML_HIP_MOE_FFN_WMMA", "GGML_HIP_MM_F32_WMMA"),
                  lines=[EXPERTS, FP32], gain=1.05),
    "gemma4": dict(files=[(*GEM, "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"),
                          (*GEM, "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")],
                   argv=["-c", "262144", "--model-draft", "@mtp-gemma-4-26B-A4B-it.gguf", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "4",
                         "--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": false}', "--ctx-checkpoints", "7", "--load-mode", "none"],
                   env=on("GGML_HIP_FA_WMMA_512"), on=on("GGML_HIP_MMQ_F16_WMMA"), lines=[ROUTED], gain=1.03),
}
SETS = {"a": ["qwen4", "inkling2"], "b": ["qwen36", "lfm25", "gemma4"], "all": list(MODELS)}
ARMS = ("X", "K", "X2"); CELLS = ("new", "pp8k", "pp32k")


def log(*a):
    print("[%5ds]" % (time.time() - T0), *a, flush=True)


def fetch(url, dst, sha):
    for _ in range(5):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(dst, "wb") as f:
                for b in iter(lambda: r.read(1 << 22), b""):
                    f.write(b); h.update(b)
            if h.hexdigest() == sha:
                return dst
            log("sha256 differs", url)
        except Exception as e:  # noqa: BLE001
            log("retry", url, repr(e)[:200])
        time.sleep(20)
    raise RuntimeError("download " + url)


def server_env(d, extra):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_", "CUDA_VISIBLE", "ROCR_VISIBLE", "HIP_VISIBLE"))}
    e.update(extra)
    if WIN:
        e["PATH"] = d + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = d
    return e


def chat(text, n):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_p": 1, "seed": 1}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))
    m = j["choices"][0]["message"]
    return dict(j["timings"], text=(m.get("reasoning_content") or "") + (m.get("content") or ""))


def buffers(t):
    """MiB of the compute buffers of the main context: card + host."""
    found = {}
    for name, mib in re.findall(r"(ROCm0|ROCm_Host|HIP0|HIP_Host)\s+compute buffer size\s*=\s*([\d.]+) MiB", t):
        found.setdefault(name, float(mib))
    return sum(found.values()) if found else None


def start(work, d, name, arm, r, tx, rows, void, buf):
    m = MODELS[name]; mdl = os.path.join(work, "m"); f = lambda n: os.path.join(mdl, n.split("/")[-1])
    argv = [os.path.join(d, "llama-server" + EXE), "-m", f(m["files"][0][2])] + COMMON + [f(x[1:]) if x[0] == "@" else x for x in m["argv"]] + ["--host", "127.0.0.1", "--port", str(PORT)]
    lf = os.path.join(work, "out", "srv_%s_%s_%d.log" % (name, arm, r)); env = server_env(d, dict(m["env"], **(m["on"] if arm == "K" else {})))
    with open(lf, "w", encoding="utf-8", errors="replace") as out:
        p = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=env, cwd=d)
        try:
            for _ in range(1200):
                if p.poll() is not None:
                    raise RuntimeError("server exit %s" % p.poll())
                try:
                    if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok":
                        break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("not ready after 10 minutes")
            x, y = tx[r % len(tx)], tx[(r + 2) % len(tx)]
            chat("The history of the printing press shows how a single technical change can reshape a society. Summarize this in one sentence.", 8)
            topics = ("a lighthouse keeper who finds a map", "two rival bakers", "a chess club in a mountain town", "a night train that never stops")
            ask = {"new": ("Write an original story of about 300 words about %s." % topics[r % 4], 256),
                   "pp8k": ("Reading %d.\n\n" % r + x["pp8k"] + "\n\nRetell this text in your own words.", 256),
                   "pp32k": ("Long reading %d: two chapters follow.\n\n" % r + y["d16k"] + "\n\n" + x["d16k"] + "\n\nRetell the end of this text in two sentences.", 64)}
            for c in CELLS:
                t = chat(*ask[c])
                rows.append({"model": name, "arm": arm, "round": r, "cell": c, "n": t["prompt_n"], "tps": t["prompt_per_second"],
                             "ms_step": t["predicted_ms"] / max(1, t["predicted_n"] - (t.get("draft_n_accepted") or 0)), "wps": t["predicted_per_second"], "text": t["text"]})
                log(name, arm, r, c, t["prompt_n"], "%.1f tok/s, writes %.1f" % (t["prompt_per_second"], t["predicted_per_second"]))
        except Exception as x:  # noqa: BLE001
            void.append("%s %s round %d: %r" % (name, arm, r, x)); log(traceback.format_exc()[-600:])
        p.terminate()
        try:
            p.wait(90)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
    time.sleep(3); t = open(lf, encoding="utf-8", errors="replace").read()
    for l in m["lines"]:
        if (l in t) != (arm == "K"):
            void.append("%s %s round %d: log line '%s' %s" % (name, arm, r, l, "there" if l in t else "missing"))
    buf.setdefault((name, arm), buffers(t))


def kld(work, d, name, tx, void):
    m = MODELS[name]; mp = os.path.join(work, "m", m["files"][0][2].split("/")[-1]); tf = os.path.join(work, "kld.txt"); base = os.path.join(work, "base.bin")
    open(tf, "w", encoding="utf-8").write("\n\n".join(t["d16k"] for t in tx)); exe = os.path.join(d, "llama-perplexity" + EXE); out = os.path.join(work, "out")
    com = [exe, "-m", mp, "-f", tf, "-c", "8192", "--chunks", "2", "--kl-divergence-base", base, "--flash-attn", "on", "--threads", "16", "--verbosity", "4"]

    def run(args, env, lf, limit):
        with open(lf, "w", encoding="utf-8", errors="replace") as f:
            try:
                rc = subprocess.run(com + args, stdout=f, stderr=subprocess.STDOUT, env=server_env(d, env), cwd=d, timeout=limit).returncode
            except subprocess.TimeoutExpired:
                rc = "time"
        return rc, open(lf, encoding="utf-8", errors="replace").read()
    t = time.time(); rc, _ = run(["-ngl", "0", "--device", "none", "-b", "1024", "-ub", "512"], {}, os.path.join(out, "kld_%s_cpu.log" % name), 2700)
    log(name, "CPU reference rc", rc, "%.0f s" % (time.time() - t))
    if rc or not os.path.exists(base):
        void.append(name + ": no CPU reference"); return None
    K = {}
    for arm, ub in (("X", 1024), ("X", 512), ("K", 1024)):
        rc, s = run(["--kl-divergence", "-ngl", "99", "--fit", "off", "-b", "1024", "-ub", str(ub)], dict(m["env"], **(m["on"] if arm == "K" else {})), os.path.join(out, "kld_%s_%s_%d.log" % (name, arm, ub)), 1500)
        v = re.findall(r"Mean\s+KLD:\s+([-\d.]+)", s)
        if rc or not v:
            void.append("%s: KL %s %d rc %s" % (name, arm, ub, rc)); continue
        if (m["lines"][0] in s) != (arm == "K"):
            void.append("%s: KL %s: kernel line %s" % (name, arm, "missing" if arm == "K" else "there"))
        K["%s%d" % (arm, ub)] = float(v[-1])
    os.remove(base)
    return K if len(K) == 3 else None


def judge(name, rows, K, buf, void, rounds):
    """-> (verdict, lines). Everything here is LIMITS.txt."""
    m = MODELS[name]; bad, L = [], ["", "## " + name, "| cell | X | K | X2 | K / mean of X and X2 | X2 / X |", "|---|---|---|---|---|---|"]; vo = [v for v in void if v.startswith(name)]
    for cell, key, title in (("pp8k", "tps", "8K prompt, tok/s"), ("pp32k", "tps", "32K prompt, tok/s"), ("new", "ms_step", "writing new text, ms per step"), ("pp8k", "ms_step", "writing after 8K, ms per step")):
        v = {a: [z[key] for z in rows if z["model"] == name and z["arm"] == a and z["cell"] == cell] for a in ARMS}
        if any(len(q) != rounds for q in v.values()):
            vo.append("%s: cell %s has %s starts" % (name, title, [len(q) for q in v.values()])); continue
        md = {a: st.median(q) for a, q in v.items()}; g = 2 * md["K"] / (md["X"] + md["X2"]); aa = md["X2"] / md["X"]
        L.append("| %s | " % title + " | ".join("%.1f (%.1f to %.1f)" % (md[a], min(v[a]), max(v[a])) for a in ARMS) + " | %.3f | %.3f |" % (g, aa))
        if key == "tps":
            if not 0.97 <= aa <= 1.03:
                vo.append("%s: %s, today against itself %.3f" % (name, title, aa))
            if g < m["gain"]:
                bad.append("%s %.3f, limit %.2f" % (title, g, m["gain"]))
        elif g > 1.01 + abs(aa - 1):
            bad.append("%s %.3f, limit %.3f" % (title, g, 1.01 + abs(aa - 1)))
    if K is None:
        vo.append(name + ": no KL numbers")
    else:
        lim = K["X1024"] + max(0.1 * K["X1024"], abs(K["X1024"] - K["X512"]))
        L.append("- KL to the CPU: today %.5f (%.5f at micro-batch 512), with the switches %.5f, limit %.5f" % (K["X1024"], K["X512"], K["K1024"], lim))
        if K["K1024"] > lim:
            bad.append("KL %.5f, limit %.5f" % (K["K1024"], lim))
    bx, bk = buf.get((name, "X")), buf.get((name, "K")); L.append("- compute buffers, card + host, MiB: today %s, with the switches %s" % (bx, bk))
    if bx is None or bk is None:
        vo.append(name + ": compute buffers not in the log")
    elif bk > bx + 32:
        bad.append("compute buffers +%.0f MiB" % (bk - bx))
    if any(z["model"] == name and not z["text"] for z in rows):
        bad.append("empty reply")
    T = {(z["cell"], z["round"], z["arm"]): z["text"] for z in rows if z["model"] == name}; q = [k for k in T if k[2] == "X"]
    L.append("- same words as today: with the switches %d, today again %d of %d (information, rounding differs)" % (sum(T[k] == T.get(k[:2] + ("K",)) for k in q), sum(T[k] == T.get(k[:2] + ("X2",)) for k in q), len(q)))
    v = "VOID" if vo else "FAIL" if bad else "PASS"
    return v, L + ["VERDICT754 %s %s %s" % (name, v, "; ".join(vo or bad) or "all limits met")]


def main():
    work, names = os.path.abspath(sys.argv[1]), SETS[sys.argv[2]]; rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    out = os.path.join(work, "out"); mdl = os.path.join(work, "m"); [os.makedirs(x, exist_ok=True) for x in (out, mdl)]
    tx = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))["rounds"]; rows, void, buf, L = [], [], {}, []
    head = lambda: ["# Row 754: AMD prompt kernels off / on / off, %s, gfx1151 %s" % (TAG, "Windows" if WIN else "Linux"), "void: %s" % void]
    save = lambda: (open(os.path.join(out, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(head() + L) + "\n"), json.dump(rows, open(os.path.join(out, "rows.json"), "w")))
    try:
        free = shutil.disk_usage(work).free >> 30; log("free disk", free, "GB")
        if free < 75 and not os.environ.get("MOCK754"):
            raise RuntimeError("free disk %d GB, 75 needed" % free)
        n = PK % TAG; sums = json.load(urllib.request.urlopen(urllib.request.Request(REL % TAG + "llama-prebuilt-sha256.json", headers=UA), timeout=120))["artifacts"]
        with cf.ThreadPoolExecutor(3) as ex:
            pk = ex.submit(fetch, REL % TAG + n, os.path.join(mdl, n), sums[n]["sha256"])
            fs = [ex.submit(fetch, HF % (a, b, c), os.path.join(mdl, c.split("/")[-1]), s) for k in names for a, b, c, s in MODELS[k]["files"]]
            a = pk.result(); z = zipfile.ZipFile(a) if WIN else tarfile.open(a); b = os.path.join(work, "bin"); z.extractall(b)
            d = next(r for r, _, f in os.walk(b) if "llama-server" + EXE in f); [f.result() for f in fs]
        log("files ready", d)
        for name in names:
            for r in range(rounds):
                for i in range(3):
                    start(work, d, name, ARMS[(i + r) % 3], r, tx, rows, void, buf)
                save()
            v, x = judge(name, rows, kld(work, d, name, tx, void), buf, void, rounds); L += x; save(); log(x[-1])
            for f in MODELS[name]["files"]:
                os.remove(os.path.join(mdl, f[2].split("/")[-1]))
    except Exception:  # noqa: BLE001
        void.append("script: " + traceback.format_exc()[-500:]); log(void[-1])
    save(); print(open(os.path.join(out, "SUMMARY.md"), encoding="utf-8").read(), flush=True)


def selftest():
    def rows(gain=1.2, wr=1.0, aa=1.0, miss=False):
        o = []
        for r in range(3):
            for a in ARMS:
                for c in CELLS:
                    if miss and a == "K" and r == 2 and c == "pp32k":
                        continue
                    base = 1000 + 3 * r
                    o.append({"model": "qwen4", "arm": a, "round": r, "cell": c, "n": 8000, "tps": base * (gain if a == "K" else aa if a == "X2" else 1), "ms_step": 20 * (wr if a == "K" else 1), "wps": 50, "text": "t"})
        return o
    k = {"X1024": 0.0201, "X512": 0.0210, "K1024": 0.0215}; b = {("qwen4", "X"): 600.0, ("qwen4", "K"): 600.0}; ok = 0
    for title, want, args in (("gain", "PASS", (rows(), k, b, [])), ("no gain", "FAIL", (rows(1.02), k, b, [])), ("slower writing", "FAIL", (rows(wr=1.02), k, b, [])), ("noisy machine", "VOID", (rows(aa=1.05), k, b, [])),
                              ("missing start", "VOID", (rows(miss=True), k, b, [])), ("KL too high", "FAIL", (rows(), dict(k, K1024=0.0222), b, [])), ("no KL", "VOID", (rows(), None, b, [])),
                              ("kernel line missing", "VOID", (rows(), k, b, ["qwen4 K round 0: log line 'x' missing"])), ("fault of another model", "PASS", (rows(), k, b, ["inkling2 K round 0: x"])),
                              ("larger buffers", "FAIL", (rows(), k, {**b, ("qwen4", "K"): 700.0}, []))):
        got = judge("qwen4", args[0], args[1], args[2], args[3], 3)[0]; ok += got == want; print("%-24s want %s got %s" % (title, want, got))
    t = "x sched_reserve:      ROCm0 compute buffer size =   356.03 MiB\ny ROCm_Host compute buffer size =   276.02 MiB\nz ROCm0 compute buffer size = 99.0 MiB\n"
    ok += buffers(t) == 356.03 + 276.02; print("%d of 11 right" % ok); return ok != 11


if __name__ == "__main__":
    sys.exit(selftest() if sys.argv[1:] == ["selftest"] else main())
