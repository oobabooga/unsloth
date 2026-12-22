#!/usr/bin/env python3
"""row 403, second part, same build and switches as run403.py. --phase kld: which Q6_K tensors matter (output.weight alone against the layer tensors; a chat prompt computes one output row, the KLD tool all rows).
--phase speed: exclusive runner, prompt speed of each possible fix at 8K and 32K."""
import argparse, json, os, statistics as S, sys, time, traceback
import vks as V
import fa
import run403 as R
log, ST = V.log, R.ST; R.SW = R.SW + ("R403_OUT",); _edit = R.edit; Q6 = {"R403_Q6_LIMIT": "100000"}
KLD = [("ub512", 512, {}), ("ub256", 256, {}), ("ub512, only output.weight on WMMA", 512, {"R403_OUT": "1"}), ("ub512, only the layer Q6_K on WMMA", 512, dict(Q6, R403_OUT="0")), ("ub512, all Q6_K on WMMA", 512, Q6)]
F32 = {"R403_MMQ_OFF": "1", "GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}  # every quantized product on hipBLAS with fp32 inputs and sums: the CPU rounds activations to int8 with one scale per 256 values and is itself not exact
REF2 = [KLD[0], KLD[1], ("CPU", 512, {}), ("ub256, all hipBLAS in fp32", 256, F32), ("ub512, hipBLAS in fp32", 512, {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}), KLD[3], KLD[4]]
SPEED = [("ub512", 512, {}), ("Q6_K on WMMA", 512, Q6), ("hipBLAS in fp32", 512, {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}), ("hipBLAS in bf16", 512, {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "bf16"}), ("ub256", 256, {}), ("ub512 again", 512, {})]


def edit(Sd):
    _edit(Sd); p = os.path.join(Sd, "ggml/src/ggml-cuda/mm.cu"); q = open(p).read()
    a = "    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {\n"; b = "ggml_type_name(a->type) + t]++"; assert q.count(a) == 1 and q.count(b) == 1
    q = q.replace(b, "ggml_type_name(a->type) + t + (strcmp(a->name, \"output.weight\") == 0 ? \" (output)\" : \"\")]++")
    q = q.replace(a, "    static const char * t_out = getenv(\"R403_OUT\");\n    bool use_mmq = ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0);\n    if (t_out != nullptr && ne11 > 8 && src0->type == GGML_TYPE_Q6_K && strcmp(src0->name, \"output.weight\") == 0) {\n        use_mmq = atoi(t_out) != 0;\n    }\n    if (use_mmq) {\n"); open(p, "w").write(q)


R.edit = edit


def check(n, c):
    if n.startswith("CPU"):
        return not c
    if n == "ub512, all hipBLAS in fp32":
        return all(k.endswith(("in fp32", "in fp32 (output)")) for k in c if k.startswith("hipblas")) and not any(k.startswith("wmma ") for k in c)
    s = lambda k, out: sum(v for x, v in c.items() if x.startswith(k + " q6_K") and x.endswith("(output)") == out)  # noqa: E731
    hl, ho, wl, wo = s("hipblas", False), s("hipblas", True), s("wmma", False), s("wmma", True)
    return {"ub512": hl and ho, "ub512, hipBLAS in fp32": hl and ho, "ub256, all hipBLAS in fp32": not wl and not wo and hl, "ub256": not hl and not ho and wl and wo, "ub512, only output.weight on WMMA": hl and not ho and wo, "ub512, only the layer Q6_K on WMMA": not hl and ho and wl, "ub512, all Q6_K on WMMA": not hl and not ho and wl and wo}[n]


Q6F = ("Qwen3.5-9B-Q6_K.gguf", "91898433cf5ce0a8f45516a4cc3e9343b6e01d052d01f684309098c66a326c59", 7458301152)


def speed(B, m, rounds, t_end, tag):
    g = {}
    for rd in range(rounds):
        if time.time() > t_end:
            log("stopped after", rd, "rounds"); break
        for i in range(len(SPEED)):
            n, ub, sw = SPEED[(i + rd) % len(SPEED)]; rc, t = R.cap([V.tool(B, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", str(ub), "-p", "8192,32768", "-n", "0", "-r", "1", "-o", "jsonl"], "bench.log", R.env(B, sw)); v = [json.loads(x) for x in t.splitlines() if x.startswith("{")]; c = R.counts(t); h = sum(x for k, x in c.items() if k.startswith("hipblas q6_K"))
            if rc or len(v) != 2 or (h > 0) == (n in ("Q6_K on WMMA", "ub256")):
                ST["void"].append("bench %s rc %s calls %s" % (n, rc, c))
            for x in v:
                g.setdefault(x["n_prompt"], {}).setdefault(n, []).append(round(x["avg_ts"], 2))
            log("bench", tag, rd, n, {k: x[n][-1] for k, x in g.items() if n in x}, c)
    return ["", "## " + tag, "", "| prompt | arm | tok/s | against ub512 | rounds |", "|---|---|---|---|---|"] + ["| %d | %s | %.1f | %+.2f%% | %s |" % (k, n, S.median(v), 100 * (S.median(v) / S.median(d["ub512"]) - 1), v) for k, d in g.items() for n, v in d.items()]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--phase"); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); L = []; t_end = time.time() + 95 * 60
    try:
        repo, rev, fs = fa.HF["q35"]; f, sha, n = fs["q4"]; m = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), m, sha, n); log("model", msg); B = R.build(W); f6, sha, n = Q6F; m6 = os.path.join(W, "m", f6); ok6, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f6), m6, sha, n); log("model", msg)
        if not ok or not ok6:
            ST["void"].append("download")
        elif B and a.phase == "speed":
            L = speed(B, m, a.rounds, t_end, f); L += speed(B, m6, 3, t_end, f6)
        elif B and a.phase == "lay":  # what a chat prompt gets: one output row, so output.weight never goes to hipBLAS; only the layer tensors differ
            for tag, mm, ctx in ((" Q6_K file, to fp32 products", m6, ((8192, 4), (32768, 2))), (" UD-Q4_K_XL, to fp32 products", m, ((8192, 4),))):
                R.ARMS, R.check, R.REF_SW, R.TAG, R.CTX = [KLD[0], KLD[2], KLD[4], KLD[1]], check, F32, tag, ctx; R.kld(W, B, mm)
        elif B:
            R.ARMS, R.check, R.REF_SW, R.TAG = REF2, check, F32, " to fp32 products"; R.kld(W, B, m); R.ARMS, R.REF_SW, R.TAG = [a for a in KLD] + [("ub512, all hipBLAS in fp32", 512, F32)], None, " to the CPU"; R.kld(W, B, m); R.ARMS, R.REF_SW, R.CTX, R.TAG = [KLD[0], KLD[1], KLD[4]], F32, ((8192, 4),), " Q6_K file, to fp32 products"; R.kld(W, B, m6)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    R.summary(False); p = os.path.join(V.OUT, "SUMMARY.md"); open(p, "a").write("\n".join(L) + "\n"); print(open(p).read(), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
