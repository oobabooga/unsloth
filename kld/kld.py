#!/usr/bin/env python3
"""Round 10 Qwen4 HIP numerics: llama-perplexity KLD of NEW (and kill-switch / pin-reverted variants) vs OLDS logits, gfx1151 Linux ROCm.

  kld.py --work W

Builds (same flags as build10.py): OLDS (r9 source tarball), NEW (round 10 tree), and NEW with one or more round-10 pin merges reverted
(patches/minus*.diff, generated with `git revert -m 1` of the pin merge on the round 10 tree). Model Qwen4-35B-A3B UD-Q4_K_XL (public).
Settings: a = -c 512 --chunks 40 (default ubatch), b = -c 512 --chunks 16 -ub 4. Base logits from OLDS in each setting.
Outputs W/out/kld.jsonl, kld.md, text.jsonl (llama-completion greedy 128 md5 per arm), logs.
"""
import argparse, glob, hashlib, json, os, shutil, subprocess, sys, tarfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "v2"))
import build10 as B  # noqa: E402

HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/"
FILES = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144),
         ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240)]
ALLOFF = {"GGML_CUDA_FUSE_NORM_JOIN": "0", "GGML_CUDA_SSM_CONV_FUSE_PREFILL": "0", "LLAMA_KV_FINITE": "0", "GGML_CUDA_FUSE_GEMMA4_TAIL": "0",
          "GGML_HIP_HC_MIX2": "0", "LLAMA_MTP_ASYNC_HROWS": "0", "LLAMA_LOGITS_TOPK": "0", "GGML_CUDA_FA_SPARSE_BATCH": "0"}
VARIANTS = ["minus617", "minus616", "minus615", "minus614", "minus613", "minus612", "minusHIP6", "minusAll13"]
PROMPT = ("Explain, step by step, how a bicycle stays upright while moving, and then list three common misconceptions "
          "about it with a short correction for each.")
KEEP = ("Mean PPL(Q)", "Mean PPL(base)", "Mean ln(PPL(Q)/PPL(base))", "Mean    KLD", "Maximum KLD", "99.9%   KLD", "99.0%   KLD",
        "Median  KLD", "Same top p", "RMS Δp")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args()
    W = a.work; OUT = os.path.join(W, "out"); os.makedirs(OUT, exist_ok=True)
    log = B.log
    # model download in the background
    import concurrent.futures as cf
    ex = cf.ThreadPoolExecutor(2)
    def dl(fn, size):
        d = os.path.join(W, "m", os.path.basename(fn))
        os.makedirs(os.path.dirname(d), exist_ok=True)
        for _ in range(4):
            subprocess.run(["curl", "-fL", "-C", "-", "--retry", "8", "-sS", "-o", d, HF + fn])
            if os.path.exists(d) and os.path.getsize(d) == size:
                return True
        return False
    futs = [ex.submit(dl, fn, s) for fn, s in FILES]
    # sources
    p = os.path.join(HERE, "..", "v2", "src", "new.tar.xz")
    if B.sha256(p) != B.NEW_SHA:
        log("FATAL new.tar.xz sha"); sys.exit(1)
    SN = os.path.join(W, "src_NEW"); os.makedirs(SN, exist_ok=True)
    with tarfile.open(p) as tf:
        tf.extractall(SN)
    for c in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A", "-f"],
              ["-c", "user.name=ci", "-c", "user.email=ci@localhost", "commit", "-qm", "new"]):
        subprocess.call(["git", "-C", SN] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = subprocess.run(["git", "-C", SN, "rev-parse", "HEAD^{tree}"], capture_output=True, text=True).stdout.strip()
    log("NEW tree %s %s" % (t, "== NEWTREE" if t == B.NEWTREE else "MISMATCH"))
    if t != B.NEWTREE:
        sys.exit(1)
    arc = os.path.join(W, "olds.tar.gz")
    if not B.curl(B.OLDS_URL, arc) or B.sha256(arc) != B.OLDS_SHA:
        log("FATAL OLDS"); sys.exit(1)
    SO = os.path.join(W, "src_OLDS"); os.makedirs(SO, exist_ok=True)
    with tarfile.open(arc) as tf:
        tf.extractall(SO)
    SO = os.path.join(SO, os.listdir(SO)[0])
    env, bflags, extra = B.hip_env(W, OUT)
    common = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DGGML_OPENMP=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
              "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF"] + bflags
    tg = ["llama-perplexity", "llama-completion"]
    bins = {}
    def build(name, src, bdir):
        t0 = time.time()
        if not os.path.exists(os.path.join(bdir, "build.ninja")):
            if B.run(["cmake", "-S", src, "-B", bdir] + common, os.path.join(OUT, "cmake_%s.log" % name), env=env):
                log("FATAL configure " + name); return False
        if B.run(["cmake", "--build", bdir, "--target"] + tg + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_%s.log" % name), env=env):
            log("build FAILED " + name); return False
        d = os.path.join(W, "bins", name); shutil.copytree(os.path.join(bdir, "bin"), d, dirs_exist_ok=True)
        bins[name] = d; log("built %s %.0f s" % (name, time.time() - t0)); return True
    build("OLDS", SO, os.path.join(W, "b_olds"))
    build("NEW", SN, os.path.join(W, "b_new"))
    for v in VARIANTS:
        subprocess.call(["git", "-C", SN, "reset", "-q", "--hard"]); subprocess.call(["git", "-C", SN, "clean", "-qfd"])
        if subprocess.call(["git", "-C", SN, "apply", os.path.join(HERE, "patches", v + ".diff")]):
            log("patch FAILED " + v); continue
        build(v, SN, os.path.join(W, "b_new"))
    subprocess.call(["git", "-C", SN, "reset", "-q", "--hard"])
    ok = all(f.result() for f in futs)
    log("model %s" % ("ok" if ok else "DOWNLOAD FAILED"))
    if not ok:
        sys.exit(1)
    mp = os.path.join(W, "m", os.path.basename(FILES[0][0]))
    wiki = os.path.join(HERE, "wiki.test.raw")
    log("wiki.test.raw sha256 %s" % B.sha256(wiki)[:16])
    arms = [("OLDS", "OLDS", {}), ("NEW", "NEW", {}), ("NEWall", "NEW", ALLOFF), ("NEWk617", "NEW", {"GGML_HIP_HC_MIX2": "0"})] + \
           [(v, v, {}) for v in VARIANTS if v in bins] + [("NEWall_minusAll13", "minusAll13", ALLOFF)] * ("minusAll13" in bins)
    # text (llama-completion greedy 128, the same command as the matrix)
    for name, b, e in arms:
        cmd = [os.path.join(bins[b], "llama-completion"), "-m", mp, "-ngl", "999", "-fa", "on", "-c", "4096", "-n", "128", "--temp", "0",
               "--seed", "1", "-no-cnv", "--no-display-prompt", "-p", PROMPT]
        r = subprocess.run(cmd, capture_output=True, env=dict(os.environ, **e), timeout=1800, stdin=subprocess.DEVNULL)
        row = {"arm": name, "rc": r.returncode, "md5": hashlib.md5(r.stdout).hexdigest(), "head": r.stdout[:120].decode("utf-8", "replace")}
        open(os.path.join(OUT, "text.jsonl"), "a", encoding="utf-8").write(json.dumps(row) + "\n"); log("text %s %s" % (name, row["md5"][:10]))
    for st, sargs in (("b_ub4", ["-c", "512", "--chunks", "16", "-ub", "4"]), ("a_def", ["-c", "512", "--chunks", "40"])):
        base_f = os.path.join(W, "base_%s.bin" % st)
        common_a = ["-m", mp, "-f", wiki, "-ngl", "999", "-fa", "on"] + sargs
        t0 = time.time()
        rc = B.run([os.path.join(bins["OLDS"], "llama-perplexity")] + common_a + ["--kl-divergence-base", base_f], os.path.join(OUT, "kld_%s_base.log" % st))
        log("%s base rc=%d %.0f s" % (st, rc, time.time() - t0))
        if rc:
            continue
        for name, b, e in arms:
            lf = os.path.join(OUT, "kld_%s_%s.log" % (st, name)); t0 = time.time()
            rc = B.run([os.path.join(bins[b], "llama-perplexity")] + common_a + ["--kl-divergence-base", base_f, "--kl-divergence"], lf,
                       env=dict(os.environ, **e))
            txt = open(lf, encoding="utf-8", errors="replace").read()
            keep = {k.strip(): l.split(":", 1)[1].strip() if ":" in l else l for l in txt.splitlines() for k in KEEP if l.startswith(k)}
            row = {"setting": st, "arm": name, "rc": rc, "s": round(time.time() - t0), "hcmix2_log": txt.count("hyper-connection mixer in two kernels"), **keep}
            open(os.path.join(OUT, "kld.jsonl"), "a", encoding="utf-8").write(json.dumps(row, ensure_ascii=False) + "\n")
            log("%s %s rc=%d %s" % (st, name, rc, json.dumps(keep, ensure_ascii=False)))
        os.remove(base_f)
    open(os.path.join(OUT, "kld_log.txt"), "w", encoding="utf-8").write("\n".join(B.LOGL) + "\n")


if __name__ == "__main__":
    main()
