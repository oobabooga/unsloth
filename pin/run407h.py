#!/usr/bin/env python3
"""Row 407, head sizes 64 and 128 beside 256: error of the matrix (WMMA) attention kernel's fp16 value sum on real tensors, gfx1151, with the sum split into blocks of K/V cells that go to an fp32 total.
b13559 (commit checked) + pin.patch (tile kernel with fp32 sums) + cells.patch (block sum for every head size).
Rule, fixed before the run (2026-12-23): a block size passes for a head size if its rms error against fp64 is at most 0.2% at 32K cells with F16 and Q8_0 KV and below that of one fp16 sum. The largest size that passes for 64, 128 and 256 goes into the exclusive speed run. Qwen3-4B (head 128) ran on 2026-12-23: 1,024 cells 0.197%, 512 cells 0.147%, one sum 1.46%. gpt-oss has learned attention sinks, the replay and the fp64 reference include them. Shared runner: times are an indication."""
import argparse, collections, glob, json, os, random, re, shutil, statistics as S, subprocess, sys, threading, time, traceback
import vks as V
import fa
import pinrun as P
log = V.log; ST = P.ST; ST.update(bad={}, **{"pass": {}}); HERE = P.HERE; NP, ND = 1024, 256; CELLS = (1024, 512, 256); HEAD = [256]; KEY = [""]; F32 = {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}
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
    return bins


def env(bins, b, sw, **k):
    e = P.env(bins[b], None, **k); [e.pop(x, None) for x in ("R407_TILE", "FA_ON_CPU", "GGML_CUDA_CUBLAS_COMPUTE_TYPE", "KL_KV")]; e.update(sw); return e


def right(kind, t):
    m = sum(map(int, re.findall(r"R407_MATRIX prompt batches (\d+)", t))); c = P.cnt(t).get("head %d prompt batches" % HEAD[0], 0)
    return {"tile": m == 0 and c > 0, "matrix": m > 0 and c == 0, "none": m == 0 and c == 0}[kind], "matrix %d, tile %d" % (m, c)


def calls(W, bins, m, tx):
    A = [("matrix", "pin", "matrix", {}), ("tile fp32 sums", "pin", "tile", {"R407_TILE": "1"})] + [("matrix blocks of %d" % n, "b%d" % n, "matrix", {}) for n in CELLS] + [("CPU", "pin", "none", {})]; bad = collections.defaultdict(float)
    for kv in ("f16", "q8_0"):
        d = os.path.join(W, "ops.bin"); rc, t = P.cap([os.path.join(bins["pin"], "fa_ref3"), "dump", m, tx, kv, d, "32768", str(HEAD[0]), "2048,8192,32768"], "real.log", env(bins, "pin", {})); L = []
        if rc:
            ST["void"].append("dump %s %s" % (kv, t[-300:])); continue
        for n, b, kind, sw in A:
            o = os.path.join(W, "o%d.bin" % len(L)); rc, t = P.cap([os.path.join(bins[b], "fa_ref3"), "run", "CPU" if n == "CPU" else "ROCm0", d, o], "real.log", env(bins, b, sw)); L.append("%s=%s" % (n, o)); ok, c = right(kind, t)
            if rc or not ok:
                ST["void"].append("run %s %s rc %s %s" % (kv, n, rc, c))
            if n != "CPU":
                rc, t = P.cap([os.path.join(bins[b], "fa_ref3"), "time", "ROCm0", d, "30"], "time.log", env(bins, b, sw))
                for k, us in re.findall(r"TIME n_kv (\d+) .*?median ([\d.]+) us", t):
                    ST["time"].setdefault("%s, kv %s, n_kv %s" % (KEY[0], kv, k), {})[n] = float(us)
        rc, t = P.cap([os.path.join(bins["pin"], "fa_ref3"), "cmp", d] + L, "real.log", env(bins, "pin", {}, FA_NOEMU="1", FA_STRIDE="4")); g = collections.defaultdict(list)
        for y in t.splitlines():
            if y.startswith("RESULT "):
                q = [z.strip() for z in y[7:].split("|")]; g[int(q[0].split("/")[-1]), q[1]].append([float(z.split()[-1]) for z in q[2:]])
        for (nk, an), v in sorted(g.items()):
            c = list(zip(*v)); r = 100 * S.median(c[3]); ST["fp64"]["%s, kv %s, n_kv %d | %s" % (KEY[0], kv, nk, an)] = "rms %.4f%%, worst %.3f%%" % (r, 100 * max(c[3])); log("fp64", kv, nk, an, r)
            if nk == 32768:
                bad[an] = max(bad[an], r)
        if not g:
            ST["void"].append("no fp64 result " + kv)
        for y in L:
            os.remove(y.split("=")[1])
        os.remove(d); summary()
    B = {n: bad["matrix blocks of %d" % n] for n in CELLS}; ST["bad"][KEY[0]] = dict(bad); ST["pass"][KEY[0]] = [n for n in CELLS if 0 < B[n] <= 0.2 and B[n] < bad["matrix"]]
    log("passes", KEY[0], ST["pass"][KEY[0]], dict(bad)); summary()


def summary():
    P_ = list(ST["pass"].values()); both = [n for n in CELLS if P_ and all(n in x for x in P_)]
    L = ["# Row 407: block sums in the matrix attention kernel at head sizes 64, 128 and 256, gfx1151, b13559", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "libraries: %s" % ST.get("libs")]
    L += ["", "## Rule (rms at most 0.2% at 32K cells, both KV types)"] + ["- %s: block sizes that pass %s" % x for x in ST["pass"].items()] + ["- pass in all models run: %s" % both, "", "## Worst rms at 32K cells"]
    L += ["- %s: %s" % (k, {n: "%.4f%%" % x for n, x in v.items()}) for k, v in ST["bad"].items()] + ["", "## Error against fp64, real tensors"] + ["- %s: %s" % x for x in ST["fp64"].items()]
    L += ["", "## Time per call, us (shared runner)"] + ["- %s: %s" % x for x in ST["time"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); P.save(); return L


HF = {"Llama-3.2-1B, head 64": (64, "unsloth/Llama-3.2-1B-Instruct-GGUF", "b69aef112e9f895e6f98d7ae0949f72ff09aa401", "Llama-3.2-1B-Instruct-Q8_0.gguf", "3f87a880027e7b9ea8e0da9e4009584336f352af444a0e6e5c20721ac4c7ffd1", 1321082528),
      "gpt-oss-20b, head 64, attention sinks": (64, "unsloth/gpt-oss-20b-GGUF", "d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4", "gpt-oss-20b-Q4_K_M.gguf", "c27536640e410032865dc68781d80a08b98f8db5e93575919af8ccc0568aeb4f", 11624759488),
      "Qwen3.5-9B, head 256": (256, *fa.HF["q35"][:2], *fa.HF["q35"][2]["q4"])}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
    W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True)
    try:
        bins = build(W)
        for k, (h, repo, rev, f, sha, n) in HF.items():
            if not bins or ST["void"]:
                break
            m = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), m, sha, n); log("model", msg)
            if not ok:
                ST["void"].append("download " + f); break
            HEAD[0], KEY[0] = h, k; calls(W, bins, m, os.path.join(HERE, "chat_q35.txt")); os.remove(m)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(summary()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
