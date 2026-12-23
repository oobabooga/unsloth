#!/usr/bin/env python3
"""Row 407, replies: does the fp16 value sum of the matrix (WMMA) attention kernel at head size 256 reach the answers of Qwen3.5-9B on gfx1151?
b13559 (commit checked) + pin.patch (tile kernel with fp32 sums, one-query calls as shipped) in every arm; cells.patch = matrix kernel with fp16 sums per block of K/V cells, added to an fp32 total.
Rule, fixed before the run (2026-12-22): the error reaches the replies if at 32K or 100K, F16 or Q8_0 KV, the answer KLD (one token at a time, all texts) of "tile, fp32 sums" is below half of that of "matrix" and the 95% interval of the difference is off zero.
A block form passes the error check if its rms error against fp64 is at most 0.2% at 32K cells with F16 and Q8_0 KV; the largest that passes runs in the KLD part, else the smallest.
References: F16 KV = flash attention off, matrix products in fp32, same card. Q8_0 KV (cannot run without flash attention) = the attention call alone on the CPU. Both are run on F16 at 8K as a cross check. Shared runner: speeds are an indication."""
import argparse, collections, glob, json, os, random, re, shutil, statistics as S, subprocess, sys, threading, time, traceback
import vks as V
import fa
import pinrun as P
import klstat as K
log = V.log; ST = P.ST; ST.update(texts={}, refs={}, form=None, est={}); HERE = P.HERE; NP, ND = 1024, 256; CELLS = (512, 256, 128); F32 = {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}
_count = P.count_patch


def count_patch(Sd):
    _count(Sd); p = os.path.join(Sd, "ggml/src/ggml-cuda/fattn.cu"); q = open(p).read()
    a = "    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256)"; b = "            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);\n"; assert q.count(a) == 1 and q.count(b) == 1
    q = q.replace(a, "    static const char * t_tile = getenv(\"R407_TILE\");\n    if (t_tile != nullptr && Q->ne[1] > 8) {\n        return tile_kernel;\n    }\n" + a)
    q = q.replace(b, "            { static struct c { long n = 0; ~c() { fprintf(stderr, \"R407_MATRIX prompt batches %ld\\n\", n); } } t_c; t_c.n += dst->src[0]->ne[1] > 8; }\n" + b); open(p, "w").write(q)
    p = os.path.join(Sd, "ggml/src/ggml-cuda/ggml-cuda.cu"); q = open(p).read(); a = "            return op->src[0]->type == GGML_TYPE_F32 && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);\n"; assert q.count(a) == 1
    if "FA_ON_CPU" not in q:  # test only: the attention call alone goes to the CPU
        open(p, "w").write(q.replace(a, "            { static const bool t_cpu = getenv(\"FA_ON_CPU\") != nullptr; if (t_cpu) { return false; } }\n" + a))


P.count_patch = count_patch


def build(W):
    """pin library = the one of all plain arms; then one libggml-hip per block size"""
    ck = subprocess.check_call
    bins = P.build(W)
    if not bins:
        return None
    Sd, Bd = os.path.join(W, "llama_src"), os.path.join(W, "build"); g = ["git", "-C", Sd]
    ck(g + ["checkout", "-q", "--", "."])
    ck(g + ["clean", "-fdq"])  # the build folder is outside
    for x in ("pin.patch", "cells.patch"):
        ck(g + ["apply", os.path.join(HERE, x)])
    count_patch(Sd); F = os.path.join(Sd, "ggml/src/ggml-cuda/fattn-mma-f16.cuh"); src = open(F).read(); a = "#define GGML_HIP_FA_VKQ_CELLS 0 "; assert src.count(a) == 1; H = set()
    for n in CELLS:
        t = time.time(); open(F, "w").write(src.replace(a, "#define GGML_HIP_FA_VKQ_CELLS %d " % n))
        if V.run(["cmake", "--build", Bd, "--target", "ggml-hip", "-j", str(os.cpu_count() or 16)], os.path.join(V.OUT, "build_b%d.log" % n)):
            ST["void"].append("block %d does not build" % n); return None
        d = bins["b%d" % n] = os.path.join(W, "bins", "b%d" % n); shutil.copytree(bins["pin"], d, symlinks=True)
        for f in glob.glob(os.path.join(Bd, "bin", "libggml-hip.so*")):
            q = os.path.join(d, os.path.basename(f)); os.path.lexists(q) and os.remove(q); shutil.copy2(f, q, follow_symlinks=False)
        H.add(open(os.path.realpath(os.path.join(d, "libggml-hip.so")), "rb").read()[:].__hash__()); log("built block", n, "%.0f s" % (time.time() - t))
    if len(H) != len(CELLS):
        ST["void"].append("two block libraries are the same")
    for d in bins.values():
        if V.run(["/opt/rocm/lib/llvm/bin/clang++", "-std=c++17", "-O3", "-march=haswell", "-I" + os.path.join(Sd, "include"), "-I" + os.path.join(Sd, "ggml/include"), os.path.join(HERE, "klong.cpp"), "-L" + d, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-o", os.path.join(d, "klong")], os.path.join(V.OUT, "klong_build.log")):
            ST["void"].append("klong does not build")
    return bins


def env(bins, b, sw, **k):
    e = P.env(bins[b], None, **k); [e.pop(x, None) for x in ("R407_TILE", "FA_ON_CPU", "GGML_CUDA_CUBLAS_COMPUTE_TYPE", "KL_KV")]; e.update(sw); return e


def right(kind, t):
    m = sum(map(int, re.findall(r"R407_MATRIX prompt batches (\d+)", t))); c = P.cnt(t).get("head 256 prompt batches", 0)
    return {"tile": m == 0 and c > 0, "matrix": m > 0 and c == 0, "none": m == 0 and c == 0}[kind], "matrix %d, tile %d" % (m, c)


def calls(W, bins, m, tx):
    A = [("matrix", "pin", "matrix", {}), ("tile fp32 sums", "pin", "tile", {"R407_TILE": "1"})] + [("matrix blocks of %d" % n, "b%d" % n, "matrix", {}) for n in CELLS] + [("CPU", "pin", "none", {})]; bad = collections.defaultdict(float)
    for kv in ("f16", "q8_0"):
        d = os.path.join(W, "ops.bin"); rc, t = P.cap([os.path.join(bins["pin"], "fa_ref3"), "dump", m, tx, kv, d, "32768", "256", "2048,8192,32768"], "real.log", env(bins, "pin", {})); L = []
        if rc:
            ST["void"].append("dump %s %s" % (kv, t[-300:])); continue
        for n, b, kind, sw in A:
            o = os.path.join(W, "o%d.bin" % len(L)); rc, t = P.cap([os.path.join(bins[b], "fa_ref3"), "run", "CPU" if n == "CPU" else "ROCm0", d, o], "real.log", env(bins, b, sw)); L.append("%s=%s" % (n, o)); ok, c = right(kind, t)
            if rc or not ok:
                ST["void"].append("run %s %s rc %s %s" % (kv, n, rc, c))
            if n != "CPU":
                rc, t = P.cap([os.path.join(bins[b], "fa_ref3"), "time", "ROCm0", d, "30"], "time.log", env(bins, b, sw))
                for k, us in re.findall(r"TIME n_kv (\d+) .*?median ([\d.]+) us", t):
                    ST["time"].setdefault("kv %s, n_kv %s" % (kv, k), {})[n] = float(us)
        rc, t = P.cap([os.path.join(bins["pin"], "fa_ref3"), "cmp", d] + L, "real.log", env(bins, "pin", {}, FA_NOEMU="1", FA_STRIDE="4")); g = collections.defaultdict(list)
        for y in t.splitlines():
            if y.startswith("RESULT "):
                q = [z.strip() for z in y[7:].split("|")]; g[int(q[0].split("/")[-1]), q[1]].append([float(z.split()[-1]) for z in q[2:]])
        for (nk, an), v in sorted(g.items()):
            c = list(zip(*v)); r = 100 * S.median(c[3]); ST["fp64"]["kv %s, n_kv %d | %s" % (kv, nk, an)] = "rms %.4f%%, worst %.3f%%" % (r, 100 * max(c[3])); log("fp64", kv, nk, an, r)
            if nk == 32768:
                bad[an] = max(bad[an], r)
        if not g:
            ST["void"].append("no fp64 result " + kv)
        for y in L:
            os.remove(y.split("=")[1])
        os.remove(d); summary()
    ok = [n for n in CELLS if 0 < bad["matrix blocks of %d" % n] <= 0.2]; ST["form"] = ok[0] if ok else CELLS[-1]; ST["form passes"] = bool(ok); log("block form for the replies", ST["form"], dict(bad))


def ci(d):
    r = random.Random(1); s = sorted(sum(r.choices(d, k=len(d))) / len(d) for _ in range(5000)); return [s[125], s[4874]]


def summary():
    L = ["# Row 407: does the error of the matrix attention kernel reach the replies? Qwen3.5-9B, gfx1151, b13559", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "libraries: %s" % ST.get("libs"), "block form used below: %s cells, error check passed: %s" % (ST["form"], ST.get("form passes")), "", "## Error against fp64, real tensors"] + ["- %s: %s" % x for x in ST["fp64"].items()]
    L += ["", "## Time per call, us (shared runner)"] + ["- %s: %s" % x for x in ST["time"].items()] + ["", "## KLD to the exact reference", "| tokens, KV | part | arm | texts | mean KLD | minus matrix (95% interval over blocks of 32 tokens) | texts closer than matrix | same top token |", "|---|---|---|---|---|---|---|---|"]; V_ = {}
    for cell in dict.fromkeys(k.rsplit(" | ", 1)[0] for k in ST["texts"]):
        X = [v for k, v in ST["texts"].items() if k.startswith(cell + " | ") and "matrix" in v]
        for part in ("decode", "prompt"):
            for a in dict.fromkeys(a for v in X for a in v):
                Y = [v for v in X if a in v]; M = [S.mean(v[a][part]["kld"]) for v in Y]; B = [S.mean(v["matrix"][part]["kld"]) for v in Y]; d = [x - y for v in Y for x, y in zip(v[a][part]["kld"], v["matrix"][part]["kld"])]; c = ci(d)
                L.append("| %s | %s | %s | %d | %.5f | %+.5f [%+.5f, %+.5f] | %d of %d | %.2f%% |" % (cell, "answer" if part == "decode" else "prompt", a, len(Y), S.mean(M), S.mean(d), *c, sum(x < y for x, y in zip(M, B)), len(Y), S.mean(v[a][part]["top1"] for v in Y)))
                if part == "decode" and a != "matrix" and not cell.startswith("8192"):
                    V_["%s | %s" % (cell, a)] = "below half, interval off zero" if S.mean(M) < 0.5 * S.mean(B) and c[1] < 0 else "no clear change"
    ST["verdict"] = V_; L += ["", "## Rule"] + ["- %s: %s" % x for x in V_.items()] + ["", "## The two references against each other (F16, 8K)"] + ["- %s: %s" % x for x in ST["refs"].items()] + ["", "## Texts (answer KLD, prompt KLD, prompt tok/s)"]
    L += ["- %s: %s" % (k, json.dumps({a: [round(S.mean(r["decode"]["kld"]), 5), round(S.mean(r["prompt"]["kld"]), 5), r["tok/s"]] for a, r in v.items()})) for k, v in ST["texts"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); P.save(); return L


def replies(W, bins, m, t_end):
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); chat = open(os.path.join(HERE, "chat_q35.txt"), encoding="utf-8").read(); at = [x.start() for x in re.finditer(r"<\|im_start\|>user", chat)] + [len(chat)]
    docs = ["<|im_start|>user\nSummarise this text in three paragraphs.\n\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n%s<|im_end|>\n" % (wiki[9000*i:9000*i+5000], wiki[9000*i+5000:9000*i+9000]) for i in range(140)]
    tf, ref, arm, kb = (os.path.join(W, x) for x in ("text.txt", "ref.bin", "arm.bin", "k.bin")); f = "b%d" % ST["form"]; OFF = [("off", "pin", "none", F32)]; CPU = [("cpu", "pin", "none", {"FA_ON_CPU": "1"})]
    ARMS = [("matrix", "pin", "matrix", {}), ("tile, fp32 sums", "pin", "tile", {"R407_TILE": "1"}), ("matrix, blocks", f, "matrix", {}), ("matrix again", "pin", "matrix", {})]
    PLAN = [("f16", 32768, 6), ("q8_0", 32768, 4), ("f16", 100352, 2), ("f16", 8192, 6), ("q8_0", 8192, 4), ("q8_0", 100352, 1)]
    for kv, T, n in PLAN:
        for i in range(n):
            key = "%d, %s | %s %d" % (T, kv, "chat" if i % 2 == 0 else "wiki", i // 2); nd = T // 1500 + 4; t0 = time.time(); left = t_end - t0
            if left < 1.15 * ST["est"].get("%d %s" % (T, kv), 8000 if (kv, T) == ("q8_0", 100352) else 2400 if T > 50000 else 900 if T > 10000 else 300):
                ST["warn"].append("no time left for " + key); break
            j = 5 * (i + 1) % 28; open(tf, "w", encoding="utf-8").write("".join(docs[(17 * i + x) % 130] for x in range(nd)) + (chat[at[j]:at[j + 1]] if i % 2 == 0 else docs[139 - i])); R = {}
            for a, b, kind, sw in (OFF if kv == "f16" else CPU) + (CPU if (kv, T, i) == ("f16", 8192, 0) else []) + ARMS[:4 if i == 0 else 3]:
                r = a in ("off", "cpu") and not (a == "cpu" and kv == "f16"); e = env(bins, b, dict(sw, KL_KV=kv, KL_TAIL="1", **(F32 if kv == "f16" else {}))); rc, t = P.cap([os.path.join(bins[b], "klong"), "run", m, tf, T, NP, ND, 0 if a == "off" else 1, 512, ref if r else arm], "run.log", e, 9000); ok, c = right(kind, t)
                if rc or not ok:
                    ST["void"].append("%s %s rc %s calls %s %s" % (key, a, rc, c, t[-300:])); break
                sp = float(re.findall(r"prompt ([\d.]+) tok/s", t)[0]); log(key, a, "%.1f tok/s" % sp, c)
                if r:
                    continue
                rc, t2 = P.cap([os.path.join(bins["pin"], "klong"), "cmp", ref, arm, kb], "run.log", e)
                if rc:
                    ST["void"].append("cmp %s" % t2[-200:]); break
                z = {p: {"kld": [S.mean(q[0] for q in x[y:y + 32]) for y in range(0, len(x), 32)], "top1": 100 * S.mean(q[1] for q in x)} for p, x in K.stat(kb).items()}
                if a == "cpu":
                    ST["refs"][key] = {p: [round(S.mean(x["kld"]), 6), round(x["top1"], 2)] for p, x in z.items()}; log("references", ST["refs"][key]); continue
                R[a] = dict(z, **{"tok/s": sp})
            ST["texts"][key] = R; ST["est"]["%d %s" % (T, kv)] = time.time() - t0; log("text", key, {a: round(S.mean(v["decode"]["kld"]), 5) for a, v in R.items()}, "%.0f s" % (time.time() - t0))
            if len(R) >= 3 and len({S.mean(R[a]["prompt"]["kld"]) for a, *_ in ARMS[:3]}) != 3:
                ST["void"].append("%s: two arms give the same numbers, a switch did nothing" % key)
            summary()
            if ST["void"]:
                return


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--budget-min", type=float, default=295); a = ap.parse_args()
    W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); t_end = time.time() + a.budget_min * 60
    try:
        repo, rev, fs = fa.HF["q35"]; f, sha, n = fs["q4"]; m = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), m, sha, n); log("model", msg); bins = build(W) if ok else None
        if not ok:
            ST["void"].append("download")
        elif bins and not ST["void"]:
            calls(W, bins, m, os.path.join(HERE, "chat_q35.txt"))
            if not ST["void"]:
                replies(W, bins, m, t_end)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(summary()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
