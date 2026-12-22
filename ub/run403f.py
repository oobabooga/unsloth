#!/usr/bin/env python3
"""row 403, the final pin (b13559 + pinbf.patch): hipBLAS products of quantized weights (Q6_K above 256 tokens) with BF16 inputs on Strix Point / Strix Halo. GGML_HIP_QUANT_BF16=0 = today.
1. time of one Q6_K product per weight shape: today, pin, matrix kernel. 2. prompt speed and decode, today / pin / today again. 3. KLD to the same weights with every quantized product in fp32."""
import argparse, os, re, statistics as S, subprocess, sys, traceback
import vks as V
import fa
import run403 as R
BASE_SW, _edit = R.SW, R.edit
import run403p as P  # speed() and decode() only; its import changes R, so R is set again below
log, ST = V.log, R.ST; R.SW = BASE_SW + ("GGML_HIP_QUANT_BF16",); OLD = {"GGML_HIP_QUANT_BF16": "0"}; MMQ = {"R403_Q6_LIMIT": "100000"}; F32 = {"R403_MMQ_OFF": "1", "GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}
ARMS = [("today", OLD), ("pin", {}), ("today again", OLD)]
SHAPES = "3840x2048,15360x3840,4096x1024,12288x4096,4096x4096,4096x8192,4096x12288"


def edit(Sd):
    subprocess.check_call(["git", "-C", Sd, "apply", os.path.join(R.HERE, "pinbf.patch")]); _edit(Sd)


def served(n, c, ub=512):
    s = lambda k: sum(v for x, v in c.items() if x.startswith(k))  # noqa: E731
    return s("wmma q6_K") == 0 and s("hipblas q6_K in bf16" if n.startswith("pin") else "hipblas q6_K in fp16") > 0 and s("hipblas q6_K in fp16" if n.startswith("pin") else "hipblas q6_K in bf16") == 0


R.edit = edit; P.served = served


def shapes(B, W):
    x = os.path.join(B, "mmtime"); g = {}; A = ARMS + [("matrix kernel", MMQ)]
    if V.run(["/opt/rocm/lib/llvm/bin/clang++", "-std=c++17", "-O2", "-I" + os.path.join(W, "llama_src/ggml/include"), os.path.join(R.HERE, "mmtime.cpp"), "-L" + B, "-lggml", "-lggml-base", "-Wl,-rpath,$ORIGIN", "-o", x], os.path.join(V.OUT, "mmtime_build.log")):
        ST["void"].append("mmtime does not build"); return
    for rd in range(5):
        for i in range(4):
            n, sw = A[(i + rd) % 4]; rc, t = R.cap([x, "40", SHAPES, "257,384,512,768,1120,1536,2048"], "mmtime.log", R.env(B, sw)); c = R.counts(t); v = re.findall(r"MM (\d+) (\d+) (\d+) ([\d.]+)", t)
            ok = c.get("wmma q6_K", 0) > 0 and not any(k.startswith("hipblas q6") for k in c) if n == "matrix kernel" else served(n, c)
            if rc or len(v) != 49 or not ok:
                ST["void"].append("shapes %s rc %s, %d rows, calls %s, %s" % (n, rc, len(v), c, t[-200:])); return
            for a, b, k, us in v:
                g.setdefault((int(a), int(b), int(k)), {}).setdefault(n, []).append(float(us))
    L = ["", "## One Q6_K product, us, shared runner, 5 interleaved rounds of 40", "", "| weight | tokens | today | pin (bf16) | today again | matrix kernel |", "|---|---|---|---|---|---|"]
    for (a, b, k), d in g.items():
        q = S.median(d["today"]); L.append("| %d x %d | %d | %.0f | %+.1f%% | %+.1f%% | %+.1f%% |" % (a, b, k, q, *(100 * (S.median(d[n]) / q - 1) for n in ("pin", "today again", "matrix kernel"))))
    log("\n".join(L)); ST["bench p"] = ST.get("bench p", []) + L; P.save()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=6); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); M = {}
    try:
        q, g = fa.HF["q35"], fa.HF["g12"]
        for k, (repo, rev), (f, sha, n) in (("Gemma-4-12B UD-Q4_K_XL", g[:2], g[2]["q4"]), ("Qwen3.5-9B UD-Q4_K_XL", q[:2], q[2]["q4"]), ("Qwen3.5-9B Q6_K", q[:2], P.FILES["Q6_K"])):
            M[k] = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), M[k], sha, n); log("model", msg)
            if not ok:
                ST["void"].append("download " + f)
        B = None if ST["void"] else R.build(W)
        if B:
            for k in M:
                for ub in (512, 1120, 2048) if "UD-Q4_K_XL" not in k or "Gemma" in k else (512, 1120):
                    P.speed(B, M[k], k, a.rounds, "2048,8192" if ub == 512 else "8192", ub, ARMS)
                P.decode(B, M[k], k, a.rounds, ARMS)
            shapes(B, W)
            for k in list(M)[1:]:
                R.ARMS, R.CTX, R.REF_SW, R.TAG = [("ub512", 512, OLD), ("pin", 512, {}), ("pin, ub1120", 1120, {})], ((8192, 4),), F32, " " + k; R.check = lambda n, c: served(n, c); R.kld(W, B, M[k]); P.save()
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    P.save(); print(open(os.path.join(V.OUT, "SUMMARY.md")).read(), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
