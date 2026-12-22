#!/usr/bin/env python3
"""KLD of long prompts for Qwen4-35B-A3B on gfx1151 ROCm: its long-context attention runs in the sparse tile kernel. today = fp16 sum; safe form = fp32 for two or more queries per block (sparse calls stay as today); sparse in fp32 too = 2df5b039f58.
Reference: same card, weights and F16 KV, flash attention off, hipBLAS products in fp32 (set in every arm). b13559 (commit checked). Prompt path (1,024 positions) and one-query decode (256 positions) apart."""
import argparse, array, json, os, random, re, struct, sys, time, traceback
import vks as V
import fa
import pinrun as P
log = V.log; ST = {"void": [], "warn": [], "runs": {}, "kld": {}}; P.ST["void"] = ST["void"]; HERE = P.HERE; NP, ND = 1024, 256; F32 = {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}
_run = V.run
def run(cmd, *a, **k):  # libraries only
    return _run(cmd[:cmd.index("--target") + 1] + (["llama"] if "llama-bench" in cmd else ["ggml-hip"]) + cmd[cmd.index("-j"):] if "--target" in cmd else cmd, *a, **k)
V.run = run
#      name, library, flash attention, micro-batch, env
ARMS = [("reference", "base", 0, 512, F32), ("today", "base", 1, 512, F32), ("safe form", "all", 1, 512, F32), ("sparse in fp32 too", "pin", 1, 512, F32), ("today again", "base", 1, 512, F32)]
REPO, REV = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
FILES = [("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b", 11876524128), ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240)]


def stat(p):
    d = open(p, "rb").read(); _, a, b, _ = struct.unpack("4i", d[:16]); x = array.array("f"); x.frombytes(d[16:]); return {"prompt": [x[4 * i:4 * i + 4] for i in range(a)], "decode": [x[4 * i:4 * i + 4] for i in range(a, a + b)]}


def boot(x, y, bl=32):
    df = [sum(x[i:i + bl]) / bl - sum(y[i:i + bl]) / bl for i in range(0, len(x) - bl + 1, bl)]; r = random.Random(1); s = sorted(sum(r.choices(df, k=len(df))) / len(df) for _ in range(4000)); return "%+.6f [%+.6f, %+.6f]" % (sum(df) / len(df), s[100], s[3899])


def summary():
    L = ["# Qwen4-35B-A3B UD-IQ2_XXS, KLD at long context, gfx1151 ROCm, b13559", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "", "| cell | arm | positions | KLD to the reference | minus today (95% interval) | p99 | same top token | loss, reference loss |", "|---|---|---|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %.6f | %s | %.4f | %.2f%% | %.4f, %.4f |" % (*k, r["mean"], r["minus today"], r["p99"], r["top1"], r["nll"], r["nll ref"]) for k, r in ((k.split(" | "), r) for k, r in ST["kld"].items())]
    L += ["", "## Runs and the kernels they used"] + ["- %s: %s" % (k, json.dumps(v)) for k, v in ST["runs"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1); return L


def cell(W, bins, key, m, ctx, text, t_end):
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); u, e, a = "<|im_start|>user\n", "<|im_end|>\n", "<|im_start|>assistant\n"; docs = "".join("%sSummarise this text in three paragraphs.\n\n%s%s%s%s%s" % (u, wiki[9000*i:9000*i+5000], e, a, wiki[9000*i+5000:9000*i+9000], e) for i in range(140))
    chat = open(os.path.join(HERE, "chat_q35.txt"), encoding="utf-8").read(); f = os.path.join(W, "text.txt"); nw = {65536: 130000, 131072: 390000}[ctx]
    open(f, "w", encoding="utf-8").write(docs[:nw] + chat if text == "chat" else docs); name = "%s %dK %s" % (key, ctx // 1024, text); K = {}; ref = os.path.join(W, "ref.bin"); X = lambda b: os.path.join(bins[b], "klong")  # noqa: E731
    for n, b, on, ub, sw in ARMS:
        if time.time() > t_end:
            ST["warn"].append("%s stopped before %s" % (name, n)); break
        o = ref if n == "reference" else os.path.join(W, "arm.bin"); t0 = time.time(); ev = P.env(bins[b], None); ev.pop("GGML_CUDA_CUBLAS_COMPUTE_TYPE", None); ev.update(sw)
        rc, t = P.cap([X(b), "run", m, f, ctx - 8, NP, ND, on, ub, o], "run.log", ev, 9000); c = P.cnt(t); r = ST["runs"]["%s | %s" % (name, n)] = {"rc": rc, "s": round(time.time() - t0), "line": (re.findall(r"RUN .*", t) or [t[-400:]])[0], "tile kernel": c, "flash attention log": (re.findall(r"flash_attn\s*=\s*\w+", t) or [None])[-1]}; log(name, n, r)
        if rc or (n == "reference" and c.get("head 256 calls")) or (n != "reference" and not (c.get("head 256 sparse", 0) > 1000 and c["head 256 calls"] > c["head 256 prompt batches"] > 0)):
            ST["void"].append("%s %s rc %s calls %s" % (name, n, rc, c)); summary()
            if n == "reference":
                return
            continue
        if n != "reference":
            d = os.path.join(W, "k.bin"); rc, t = P.cap([X("base"), "cmp", ref, o, d], "run.log", ev)
            if rc:
                ST["void"].append("cmp %s %s" % (name, t[-300:])); continue
            K[n] = stat(d)
            for s in ("prompt", "decode"):
                x = [z[0] for z in K[n][s]]; y = [z[0] for z in K["today"][s]] if "today" in K else x; ST["kld"]["%s | %s | %s" % (name, n, s)] = q = {"mean": sum(x) / len(x), "p99": sorted(x)[int(0.99 * len(x))], "top1": 100 * sum(z[1] for z in K[n][s]) / len(x), "nll": sum(z[2] for z in K[n][s]) / len(x), "nll ref": sum(z[3] for z in K[n][s]) / len(x), "minus today": boot(x, y)}; log("KLD", name, n, s, q)
        summary()
    os.path.exists(ref) and os.remove(ref)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--model"); ap.add_argument("--cells"); ap.add_argument("--budget-min", type=float, default=280); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); t_end = time.time() + 60 * a.budget_min
    import threading
    m = os.path.join(W, "m", os.path.basename(FILES[0][0])); R = []
    th = threading.Thread(target=lambda: R.extend(V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (REPO, REV, f), os.path.join(W, "m", os.path.basename(f)), x, n) for f, x, n in FILES)); th.start()
    try:
        bins = P.build(W)
        if bins:
            for d in bins.values():
                if V.run(["/opt/rocm/lib/llvm/bin/clang++", "-std=c++17", "-O3", "-march=haswell", "-I" + os.path.join(W, "llama_src/include"), "-I" + os.path.join(W, "llama_src/ggml/include"), os.path.join(HERE, "klong.cpp"), "-L" + d, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-o", os.path.join(d, "klong")], os.path.join(V.OUT, "klong_build.log")):
                    ST["void"].append("klong does not build")
        th.join(); log("model", R)
        if len(R) != 2 or not all(x[0] for x in R):
            ST["void"].append("download")
        elif bins and not ST["void"]:
            for c in a.cells.split(","):
                ctx, text = c.split(":"); cell(W, bins, "q4", m, int(ctx), text, t_end)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(summary()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
