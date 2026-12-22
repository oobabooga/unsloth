#!/usr/bin/env python3
"""Row 403, many texts: does the Q6_K fix bring the ANSWERS of Gemma-4-12B UD-Q4_K_XL closer to exact? 24 texts of 16K tokens in chat form, alternating: 12 end in one of the model's own essays ("chat"), 12 in a Wikipedia text as the answer ("wiki"). The last 512 tokens are fed one at a time.
Rule, fixed before the run (coordinator, 2026-12-22): a form passes if its answer KLD is below today's over all texts (paired over texts, 95% interval below 0) and not significantly above it on the chat half alone. Of two that pass, the faster one wins. The matrix kernel may cost up to 2.5% prompt speed on a model with mixed Q6_K. If only the matrix kernel passes, it is the pick.
Arms (same library, tile attention pin in all): today = hipBLAS FP16; matrix kernel; hipBLAS BF16; hipBLAS FP16 inputs with an fp32 sum. Reference: b13559 without the patch, flash attention off, matrix products in fp32. gfx1151 ROCm, micro-batch 512, F16 KV."""
import argparse, json, os, random, re, statistics as S, sys, time, traceback
import klrun as K
import pinrun as P
import vks as V
import fa
log, ST = V.log, {"void": [], "warn": [], "texts": {}}; P.ST["void"] = ST["void"]; HERE = P.HERE; T, NP, ND = 16384, 256, 512
B1 = {"GGML_HIP_Q6_K_BLAS": "1"}
ARMS = [("today", dict(B1, GGML_HIP_QUANT_BF16="0")), ("matrix kernel", {"GGML_HIP_QUANT_BF16": "0"}), ("bf16", B1), ("fp32 sum", dict(B1, GGML_HIP_QUANT_BF16="0", GGML_HIP_GEMM_FP32_SUM="1"))]


def ci(f, n):
    r = random.Random(1); s = sorted(f([r.randrange(n) for _ in range(n)]) for _ in range(5000)); return "[%+.5f, %+.5f]" % (s[125], s[4874])


def summary():
    L = ["# Q6_K in Gemma-4-12B UD-Q4_K_XL, KLD of answers over many texts, gfx1151 ROCm, b13559", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "texts: %d, %d answer tokens each after about %d tokens" % (len(ST["texts"]), ND, T - ND), ""]
    for g in ("all", "chat", "wiki"):
        X = [v for k, v in ST["texts"].items() if len(v) == len(ARMS) and (g == "all" or k.startswith(g))]; n = len(X)
        for part in ("decode", "prompt") if n >= 3 else ():
            L += ["## %s, %s texts" % ("Answer, one token at a time" if part == "decode" else "Inside the prompt", g), "", "| arm | mean KLD | minus today (95% interval over texts) | median of the text means | texts closer than today | mean without the worst 1% of tokens | same top token | median token KLD |", "|---|---|---|---|---|---|---|---|"]
            M = {a: [v[a][part]["mean"] for v in X] for a, _ in ARMS}
            for a, _ in ARMS:
                d = [x - y for x, y in zip(M[a], M["today"])]; C = ci(lambda I: sum(d[i] for i in I) / len(I), n); part == "decode" and ST.setdefault("ci", {}).__setitem__("%s | %s" % (g, a), [S.mean(d)] + [float(x) for x in C[1:-1].split(",")]); L.append("| %s | %.5f | %+.5f %s | %.5f | %d of %d | %.5f | %.2f%% | %.6f |" % (a, S.mean(M[a]), S.mean(d), C, S.median(M[a]), sum(x < 0 for x in d), n, S.mean(v[a][part]["trim"] for v in X), S.mean(v[a][part]["top1"] for v in X), S.median(v[a][part]["median"] for v in X)))
            L.append("")
    q = ST.get("ci", {})
    if "all | bf16" in q and "chat | bf16" in q:
        ST["verdict"] = {a: "PASS" if q["all | " + a][2] < 0 and not q["chat | " + a][1] > 0 else "FAIL" for a, _ in ARMS[1:]}; L.insert(4, "accuracy rule: %s%s" % (ST["verdict"], "" if len(ST["texts"]) == 24 else " (NOT FINAL, %d of 24 texts)" % len(ST["texts"])))
    L += ["- %s: %s" % (k, json.dumps({a: [round(r["decode"]["mean"], 5), round(r["decode"]["max"], 3), r["tok/s"]] for a, r in v.items()})) for k, v in ST["texts"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w")); return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--texts", type=int, default=24); ap.add_argument("--budget-min", type=float, default=290); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); t_end = time.time() + 60 * a.budget_min
    repo, rev, fs = fa.HF["g12"]; f, sha, n = fs["q4"]; m = os.path.join(W, "m", f)
    try:
        ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), m, sha, n); log("model", msg); bins = P.build(W) if ok else None
        if not ok:
            ST["void"].append("download")
        for d in (bins or {}).values():
            if V.run(["/opt/rocm/lib/llvm/bin/clang++", "-std=c++17", "-O3", "-march=haswell", "-I" + os.path.join(W, "llama_src/include"), "-I" + os.path.join(W, "llama_src/ggml/include"), os.path.join(HERE, "klong.cpp"), "-L" + d, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-o", os.path.join(d, "klong")], os.path.join(V.OUT, "klong_build.log")):
                ST["void"].append("klong does not build")
        if bins and not ST["void"]:
            wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); chat = open(os.path.join(HERE, "chat_g12.txt"), encoding="utf-8").read(); at = [x.start() for x in re.finditer(r"<\|turn>user", chat)] + [len(chat)]
            docs = ["<|turn>user\nSummarise this text in three paragraphs.\n\n%s<turn|>\n<|turn>model\n%s<turn|>\n" % (wiki[9000*i:9000*i+5000], wiki[9000*i+5000:9000*i+9000]) for i in range(140)]
            tf, ref, arm, kb = (os.path.join(W, x) for x in ("text.txt", "ref.bin", "arm.bin", "k.bin")); X = lambda b: os.path.join(bins[b], "klong")  # noqa: E731
            for i in range(a.texts):
                if time.time() > t_end:
                    ST["warn"].append("time limit after %d texts" % i); break
                open(tf, "w", encoding="utf-8").write("".join(docs[(5 * i + j) % 140] for j in range(10)) + (chat[at[i // 2]:at[i // 2 + 1]] if i % 2 == 0 else docs[139 - i])); R = {}; key = "%s %d" % ("chat" if i % 2 == 0 else "wiki", i // 2)
                for n, sw in [("reference", K.F32)] + ARMS:
                    r = n == "reference"; e = P.env(bins["base" if r else "pin"], None); [e.pop(k, None) for k in ("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "GGML_HIP_Q6_K_BLAS", "GGML_HIP_QUANT_BF16", "GGML_HIP_GEMM_FP32_SUM")]; e.update(sw); e["KL_TAIL"] = "1"
                    rc, t = P.cap([X("base" if r else "pin"), "run", m, tf, T, NP, ND, 0 if r else 1, 512, ref if r else arm], "run.log", e, 1800); c = P.cnt(t)
                    if rc or bool(c.get("head 512 calls")) == r:
                        ST["void"].append("text %s %s rc %s calls %s %s" % (key, n, rc, c, t[-300:])); break
                    if not r:
                        rc, t2 = P.cap([X("base"), "cmp", ref, arm, kb], "run.log", e)
                        if rc:
                            ST["void"].append("cmp"); break
                        s = K.stat(kb); R[n] = {"tok/s": float(re.findall(r"prompt ([\d.]+) tok/s", t)[0])}
                        for part, z in s.items():
                            x = sorted(q[0] for q in z); R[n][part] = {"mean": sum(x) / len(x), "median": S.median(x), "max": x[-1], "trim": S.mean(x[:int(0.99 * len(x))]), "top1": 100 * sum(q[1] for q in z) / len(z)}
                ST["texts"][key] = R; log("text", key, {k: round(v["decode"]["mean"], 5) for k, v in R.items()})
                if len(R) == 4 and len({v["decode"]["mean"] for v in R.values()}) != 4:
                    ST["void"].append("text %s: two arms give the same numbers, a switch did nothing" % key)
                summary()
                if ST["void"]:
                    break
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(summary()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
