#!/usr/bin/env python3
"""Q6_K layer tensors (row 403), Gemma-4 KLD of long prompts on gfx1151 ROCm. Every arm but the reference has the tile attention pin and runs as shipped.
today = Q6_K on hipBLAS (fp16 sum) above 256 tokens; Q6_K on the matrix kernel; hipBLAS with an fp32 sum (changes every fp16 hipBLAS product, not only Q6_K); today again.
Reference: same card, weights and F16 KV, flash attention off, matrix products in fp32. b13559 (commit checked). Prompt path (1,024 positions) and one-query decode (256 positions) apart."""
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
OLD = {"GGML_HIP_Q6_K_BLAS": "1"}
ARMS = [("reference", "base", 0, 512, F32), ("today", "pin", 1, 512, OLD), ("Q6_K on the matrix kernel", "pin", 1, 512, {}), ("hipBLAS with fp32 sum", "pin", 1, 512, dict(OLD, GGML_HIP_GEMM_FP32_SUM="1")), ("today again", "pin", 1, 512, OLD)]


def stat(p):
    d = open(p, "rb").read(); _, a, b, _ = struct.unpack("4i", d[:16]); x = array.array("f"); x.frombytes(d[16:]); return {"prompt": [x[4 * i:4 * i + 4] for i in range(a)], "decode": [x[4 * i:4 * i + 4] for i in range(a, a + b)]}


def boot(x, y, bl=32):
    df = [sum(x[i:i + bl]) / bl - sum(y[i:i + bl]) / bl for i in range(0, len(x) - bl + 1, bl)]; r = random.Random(1); s = sorted(sum(r.choices(df, k=len(df))) / len(df) for _ in range(4000)); return "%+.6f [%+.6f, %+.6f]" % (sum(df) / len(df), s[100], s[3899])


def summary():
    L = ["# Q6_K in the layers, Gemma-4 KLD at long context, tile pin in every arm, gfx1151 ROCm, b13559", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "", "| cell | arm | positions | KLD to the reference | minus today (95% interval) | p99 | same top token | loss, reference loss |", "|---|---|---|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %.6f | %s | %.4f | %.2f%% | %.4f, %.4f |" % (*k, r["mean"], r["minus today"], r["p99"], r["top1"], r["nll"], r["nll ref"]) for k, r in ((k.split(" | "), r) for k, r in ST["kld"].items())]
    L += ["", "## Runs and the kernels they used"] + ["- %s: %s" % (k, json.dumps(v)) for k, v in ST["runs"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1); return L


def cell(W, bins, key, m, ctx, text, t_end):
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); u, e, a = "<|turn>user\n", "<turn|>\n", "<|turn>model\n"; docs = "".join("%sSummarise this text in three paragraphs.\n\n%s%s%s%s%s" % (u, wiki[9000*i:9000*i+5000], e, a, wiki[9000*i+5000:9000*i+9000], e) for i in range(140))
    chat = open(os.path.join(HERE, "chat_g12.txt"), encoding="utf-8").read(); f = os.path.join(W, "text.txt"); nw = {65536: 130000, 131072: 390000}[ctx]
    open(f, "w", encoding="utf-8").write(docs[:nw] + chat if text == "chat" else docs); name = "%s %dK %s" % (key, ctx // 1024, text); K = {}; ref = os.path.join(W, "ref.bin"); X = lambda b: os.path.join(bins[b], "klong")  # noqa: E731
    for n, b, on, ub, sw in ARMS:
        if time.time() > t_end:
            ST["warn"].append("%s stopped before %s" % (name, n)); break
        o = ref if n == "reference" else os.path.join(W, "arm.bin"); t0 = time.time(); ev = P.env(bins[b], None); ev.pop("GGML_CUDA_CUBLAS_COMPUTE_TYPE", None); ev.update(sw)
        rc, t = P.cap([X(b), "run", m, f, ctx - 8, NP, ND, on, ub, o], "run.log", ev, 9000); c = P.cnt(t); r = ST["runs"]["%s | %s" % (name, n)] = {"rc": rc, "s": round(time.time() - t0), "line": (re.findall(r"RUN .*", t) or [t[-400:]])[0], "tile kernel": c, "flash attention log": (re.findall(r"flash_attn\s*=\s*\w+", t) or [None])[-1]}; log(name, n, r)
        if rc or (n == "reference" and c.get("head 512 calls")) or (n != "reference" and not (c.get("head 512 prompt batches") and c["head 512 calls"] > c["head 512 prompt batches"])):
            ST["void"].append("%s %s rc %s calls %s" % (name, n, rc, c)); summary()
            if n == "reference":
                return
            continue
        if n != "reference":
            d = os.path.join(W, "k.bin"); rc, t = P.cap([X("base"), "cmp", ref, o, d], "run.log", ev)
            if rc:
                ST["void"].append("cmp %s %s" % (name, t[-300:])); continue
            K[n] = stat(d)
            if n in ("Q6_K on the matrix kernel", "hipBLAS with fp32 sum") and K[n] == K.get("today"):
                ST["void"].append("%s: %s gives the numbers of today, the switch did nothing" % (name, n))
            for s in ("prompt", "decode"):
                x = [z[0] for z in K[n][s]]; y = [z[0] for z in K["today"][s]] if "today" in K else x; ST["kld"]["%s | %s | %s" % (name, n, s)] = q = {"mean": sum(x) / len(x), "p99": sorted(x)[int(0.99 * len(x))], "top1": 100 * sum(z[1] for z in K[n][s]) / len(x), "nll": sum(z[2] for z in K[n][s]) / len(x), "nll ref": sum(z[3] for z in K[n][s]) / len(x), "minus today": boot(x, y)}; log("KLD", name, n, s, q)
        summary()
    os.path.exists(ref) and os.remove(ref)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--model"); ap.add_argument("--cells"); ap.add_argument("--budget-min", type=float, default=280); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); t_end = time.time() + 60 * a.budget_min
    import threading
    repo, rev, fs = fa.HF[a.model]; f, sha, n = fs["q4"]; m = os.path.join(W, "m", f); R = []
    th = threading.Thread(target=lambda: R.append(V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), m, sha, n))); th.start()
    try:
        bins = P.build(W)
        if bins:
            for d in bins.values():
                if V.run(["/opt/rocm/lib/llvm/bin/clang++", "-std=c++17", "-O3", "-march=haswell", "-I" + os.path.join(W, "llama_src/include"), "-I" + os.path.join(W, "llama_src/ggml/include"), os.path.join(HERE, "klong.cpp"), "-L" + d, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-o", os.path.join(d, "klong")], os.path.join(V.OUT, "klong_build.log")):
                    ST["void"].append("klong does not build")
        th.join(); log("model", R)
        if not R or not R[0][0]:
            ST["void"].append("download")
        elif bins and not ST["void"]:
            for c in a.cells.split(","):
                ctx, text = c.split(":"); cell(W, bins, a.model, m, int(ctx), text, t_end)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(summary()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
