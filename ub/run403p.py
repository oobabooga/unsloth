#!/usr/bin/env python3
"""row 403, the pin (b13559 + pin.patch): Q6_K stays on the matrix kernel (GGML_HIP_Q6_K_BLAS=1 = today), and hipBLAS with fp16 inputs and an fp32 sum (GGML_HIP_GEMM_FP32_SUM=1).
Speed: prompts of 2,048 and 8,192 tokens, micro-batch 512, interleaved rounds with today twice; then micro-batch 2,048. KLD against the same weights with every quantized product in fp32 on the GPU."""
import argparse, json, os, statistics as S, subprocess, sys, time, traceback
import vks as V
import fa
import run403 as R
log, ST = V.log, R.ST; NEW = ("GGML_HIP_Q6_K_BLAS", "GGML_HIP_GEMM_FP32_SUM"); R.SW = R.SW + NEW + ("R403_IQ2_BLAS",); _edit = R.edit
OLD = {"GGML_HIP_Q6_K_BLAS": "1"}; SUM = dict(OLD, GGML_HIP_GEMM_FP32_SUM="1"); BF = dict(OLD, GGML_CUDA_CUBLAS_COMPUTE_TYPE="bf16"); F32 = {"R403_MMQ_OFF": "1", "GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}; IQ = {"R403_IQ2_BLAS": "1"}
SPEED = [("today", OLD), ("pin", {}), ("today again", OLD), ("hipBLAS, fp32 sum", SUM), ("hipBLAS in bf16", BF)]
KQ6 = [("ub512", 512, OLD), ("ub512 again", 512, OLD), ("pin", 512, {}), ("hipBLAS, fp32 sum", 512, SUM), ("hipBLAS in bf16", 512, BF), ("ub256", 256, OLD)]
KUB = [("ub512", 512, OLD), ("ub1120", 1120, OLD), ("pin, ub1120", 1120, {}), ("hipBLAS in bf16, ub1120", 1120, BF), ("ub2048", 2048, OLD), ("pin, ub2048", 2048, {}), ("hipBLAS in bf16, ub2048", 2048, BF)]  # phase ub: above the crossover
KIQ = [("ub512", 512, {}), ("IQ2 on hipBLAS fp16", 512, IQ), ("IQ2 on hipBLAS, fp32 sum", 512, dict(IQ, GGML_HIP_GEMM_FP32_SUM="1")), ("IQ2 on hipBLAS in fp32", 512, dict(IQ, GGML_CUDA_CUBLAS_COMPUTE_TYPE="f32"))]
FILES = {"UD-Q4_K_XL": None, "Q6_K": ("Qwen3.5-9B-Q6_K.gguf", "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59", 7458301152), "UD-IQ2_M": ("Qwen3.5-9B-UD-IQ2_M.gguf", "a31b6b4c603ddd66b5496ee065c9dd13b2b6de77dce9e5d59609aef8d39868e7", 3649365216)}


def edit(Sd):
    subprocess.check_call(["git", "-C", Sd, "apply", os.path.join(R.HERE, "pin.patch")]); _edit(Sd)
    p = os.path.join(Sd, "ggml/src/ggml-cuda/mmq.cu"); q = open(p).read(); a = '        static const char * t_off = getenv("R403_MMQ_OFF");\n'; assert q.count(a) == 1
    open(p, "w").write(q.replace(a, a + '        static const char * t_iq2 = getenv("R403_IQ2_BLAS");\n        if (t_iq2 != nullptr && n_experts == 0 && (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS)) {\n            return ne11 <= 128;\n        }\n'))
    p = os.path.join(Sd, "ggml/src/ggml-cuda/mm.cu"); q = open(p).read(); a = '? " in fp16" : " in bf16"'; assert q.count(a) == 1
    open(p, "w").write(q.replace(a, '? (dst->type == GGML_TYPE_F32 ? " in fp16 with fp32 sum" : " in fp16") : " in bf16"'))


R.edit = edit


def served(n, c, ub=512):
    s = lambda k: sum(v for x, v in c.items() if x.startswith(k))  # noqa: E731
    if "IQ2" in n:
        return s("hipblas iq2") > 0 and s("wmma iq2") == 0 and (s("hipblas iq2_s in " + ("fp16 with fp32 sum" if n.endswith("sum") else "fp32" if n.endswith("fp32") else "fp16")) > 0)
    if n.startswith("pin") or n == "ub256":
        return s("hipblas q6_K") == 0 and s("wmma q6_K") > 0
    if n.startswith("hipBLAS"):
        return s("hipblas q6_K in " + ("bf16" if "bf16" in n else "fp16 with fp32 sum")) > 0 and s("wmma q6_K") == 0
    return s("hipblas q6_K in fp16") > 0 and s("hipblas q6_K in fp16 with") == 0 and s("wmma q6_K") == 0


def speed(B, m, tag, rounds, prompts, ub, arms):
    g = {}
    for rd in range(rounds):
        for i in range(len(arms)):
            n, sw = arms[(i + rd) % len(arms)]; rc, t = R.cap([V.tool(B, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", str(ub), "-p", prompts, "-n", "0", "-r", "1", "-o", "jsonl"], "bench.log", R.env(B, sw)); v = [json.loads(x) for x in t.splitlines() if x.startswith("{")]; c = R.counts(t)
            if rc or len(v) != len(prompts.split(",")) or not served(n, c):
                ST["void"].append("bench %s %s rc %s calls %s" % (tag, n, rc, c))
            for x in v:
                g.setdefault(x["n_prompt"], {}).setdefault(n, []).append(round(x["avg_ts"], 2))
    L = ["", "## Prompt speed, %s, micro-batch %d, %s runner, %d interleaved rounds" % (tag, ub, "exclusive" if "speed" in sys.argv else "shared", rounds), "", "| prompt | arm | tok/s | median against today | median of per-round ratios | rounds |", "|---|---|---|---|---|---|"]
    for k, d in g.items():
        for n, v in d.items():
            L.append("| %d | %s | %.1f | %+.2f%% | %+.2f%% | %s |" % (k, n, S.median(v), 100 * (S.median(v) / S.median(d["today"]) - 1), 100 * (S.median(a / b for a, b in zip(v, d["today"])) - 1), v))
    log("\n".join(L)); ST["bench p"] = ST.get("bench p", []) + L; save(); return L


def decode(B, m, tag, rounds, arms):  # calls of one token never reach hipBLAS, so no kernel check here
    g = {}
    for rd in range(rounds):
        for i in range(len(arms)):
            n, sw = arms[(i + rd) % len(arms)]; rc, t = R.cap([V.tool(B, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-p", "0", "-n", "128", "-r", "1", "-o", "jsonl"], "bench.log", R.env(B, sw)); v = [json.loads(x) for x in t.splitlines() if x.startswith("{")]
            if rc or len(v) != 1:
                ST["void"].append("decode %s %s rc %s" % (tag, n, rc)); continue
            g.setdefault(n, []).append(round(v[0]["avg_ts"], 3))
    L = ["", "## Decode speed, %s, %d interleaved rounds" % (tag, rounds), "", "| arm | tok/s | median against today | rounds |", "|---|---|---|---|"] + ["| %s | %.2f | %+.2f%% | %s |" % (n, S.median(v), 100 * (S.median(v) / S.median(g["today"]) - 1), v) for n, v in g.items() if g.get("today")]
    log("\n".join(L)); ST["bench p"] = ST.get("bench p", []) + L; save()


def a_phase():
    return "--phase" in sys.argv


def save():
    R.summary(False); open(os.path.join(V.OUT, "SUMMARY.md"), "a").write("\n".join(ST.get("bench p", [])) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=8); ap.add_argument("--phase", default="all"); ap.add_argument("--prompts", default="2048,8192"); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); M = {}
    try:
        repo, rev, fs = fa.HF["q35"]; FILES["UD-Q4_K_XL"] = (fs["q4"][0], fs["q4"][1], fs["q4"][2])
        for k, (f, sha, n) in FILES.items():
            if k == "UD-IQ2_M" and a.phase != "all" or k == "UD-Q4_K_XL" and a.phase == "ub":
                continue
            M[k] = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), M[k], sha, n); log("model", msg)
            if not ok:
                ST["void"].append("download " + f)
        if a.phase in ("ub", "speed"):
            repo, rev, fs = fa.HF["g12"]; f, sha, n = fs["q4"]; M["Gemma-4-12B UD-Q4_K_XL"] = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), M["Gemma-4-12B UD-Q4_K_XL"], sha, n); log("model", msg)
            if not ok:
                ST["void"].append("download " + f)
        B = None if ST["void"] else R.build(W)
        if B and a.phase == "ub":
            for k, ubs in (("Gemma-4-12B UD-Q4_K_XL", (1120, 512, 2048)), ("Q6_K", (1120, 1024, 1536, 2048))):
                for ub in ubs:
                    speed(B, M[k], k, a.rounds, "8192", ub, SPEED[:3] + SPEED[4:])
            R.ARMS, R.CTX, R.REF_SW, R.TAG = KUB, ((8192, 4),), F32, " Q6_K"; R.check = lambda n, c: served(n.split(", ub")[0], c); R.kld(W, B, M["Q6_K"]); save(); B = None
        if B:
            for k in ("UD-Q4_K_XL", "Q6_K") + (("Gemma-4-12B UD-Q4_K_XL",) if a.phase == "speed" else ()):
                speed(B, M[k], k, a.rounds, a.prompts, 512, SPEED if a.phase == "all" else SPEED[:3] + SPEED[4:])
                if a.phase == "speed":
                    decode(B, M[k], k, a.rounds, SPEED[:3])
            for k in ("UD-Q4_K_XL", "Q6_K") if a.phase == "all" else ():
                speed(B, M[k], k, 4, "8192", 2048, SPEED[:3])
            for k, arms, ctx in () if a.phase == "speed" else (("Q6_K", KQ6, ((8192, 4),)), ("UD-Q4_K_XL", KQ6, ((8192, 4), (32768, 2))), ("UD-IQ2_M", KIQ, ((8192, 4),))):
                R.ARMS, R.CTX, R.REF_SW, R.TAG = arms, ctx, F32, " " + k; R.check = lambda n, c, q=k: ("ub512" == n and c.get("wmma iq2_s", 0) > 0) if q == "UD-IQ2_M" and n == "ub512" else served(n, c); R.kld(W, B, M[k]); save()
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    save(); print(open(os.path.join(V.OUT, "SUMMARY.md")).read(), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
