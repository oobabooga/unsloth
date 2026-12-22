#!/usr/bin/env python3
"""vk376.py (row 376): GGML_VK_FA_DIRECT_512 on the Windows Radeon 8060S (Vulkan, 32 KiB workgroup memory), Gemma-4-26B, AMD CI.
Source = ggml-org/llama.cpp b13559 (commit checked) + v.patch (the two commits of pin #754; its attention shaders and shader choice are the r15 ones).
1. the op alone on real tensors, stock and direct shader against fp64. 2. KLD against the Q8_0 model on the model's own chat answers: reference on the
CPU (neither shader), then on each shader. No speed numbers (shared runner). Public models, anonymous, sha256 = LFS oid."""
import argparse, array, collections, json, os, random, re, shutil, statistics as S, subprocess, sys, threading, time, traceback
import vks as V
import fa

SW = fa.SW = "GGML_VK_FA_DIRECT_512"; MARK = "selected direct512"; ST = fa.ST; log = V.log; HERE = os.path.dirname(os.path.abspath(__file__))
TARGETS = ["llama-bench", "llama-perplexity", "llama-server", "test-backend-ops", "fa_ref"]


def build(W, patch):
    Sd, Bd = os.path.join(W, "llama_src"), os.path.join(W, "build")
    for _ in range(3):
        c = subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "-q", "--depth", "1", "--branch", fa.TAG, "https://github.com/ggml-org/llama.cpp", Sd], capture_output=True, text=True, timeout=1800)
        if not c.returncode:
            break
        shutil.rmtree(Sd, ignore_errors=True); time.sleep(20)
    head = subprocess.run(["git", "-C", Sd, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != fa.COMMIT:
        ST["void"].append("source commit %r %s" % (head, c.stderr[-300:])); return None
    subprocess.run(["git", "-C", Sd, "config", "core.autocrlf", "false"])
    if V.run(["git", "-C", Sd, "apply", os.path.join(HERE, patch)], os.path.join(V.OUT, "patch.log")):
        ST["void"].append(patch + " does not apply"); return None
    P = os.path.join(Sd, "tools", "perplexity", "perplexity.cpp"); q = open(P, encoding="utf-8").read()  # test tool only: chat markers as tokens, per-token KLD
    a, b = "common_tokenize(ctx, params.prompt, true);", "    std::sort(kld_values.begin(), kld_values.end());"; assert q.count(a) == 2 and q.count(b) == 1
    q = q.replace(a, 'common_tokenize(ctx, params.prompt, true, getenv("PPL_SPECIAL") != nullptr);')
    q = q.replace(b, '    if (const char * f = getenv("KLD_DUMP")) { FILE * o = fopen(f, "wb"); fwrite(kld_values.data(), 4, kld_values.size(), o); fclose(o); }\n' + b); open(P, "w", encoding="utf-8", newline="\n").write(q)
    shutil.copy2(os.path.join(HERE, "fa_ref.cpp"), os.path.join(Sd, "tools", "perplexity", "fa_ref.cpp"))
    with open(os.path.join(Sd, "tools", "perplexity", "CMakeLists.txt"), "a", encoding="utf-8", newline="\n") as f:
        f.write('\nadd_executable(fa_ref fa_ref.cpp)\ntarget_link_libraries(fa_ref PRIVATE llama ggml ${CMAKE_THREAD_LIBS_INIT})\ntarget_compile_features(fa_ref PRIVATE cxx_std_17)\n'
                'if(MSVC)\n  target_compile_options(fa_ref PRIVATE /O2 /arch:AVX2 /fp:fast)\nelse()\n  target_compile_options(fa_ref PRIVATE -O3 -march=haswell -w -fassociative-math -fno-signed-zeros -fno-trapping-math)\nendif()\n')
    r = V.vk_env(W)
    if r is None:
        ST["void"].append("Vulkan SDK"); return None
    e, extra = r; t = time.time()
    fl = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF"] + extra
    if V.run(["cmake", "-S", Sd, "-B", Bd] + fl, os.path.join(V.OUT, "cmake.log"), env=e) or V.run(["cmake", "--build", Bd, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(V.OUT, "build.log"), env=e):
        ST["void"].append("build failed"); return None
    log("built %.0f s" % (time.time() - t)); return os.path.join(Bd, "bin")


def ops(d):
    for on in ("0", "1"):
        rc, t = fa.cap([V.tool(d, "test-backend-ops"), "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT", "-p", "hsk=512"], "ops_%s.log" % on, fa.env(d, on))
        ST["ops"]["head 512, switch " + on] = r = {"rc": rc, "passed": (re.findall(r"(\d+/\d+) tests passed", t) or [None])[-1], "FAIL": [x[:300] for x in t.splitlines() if "FAIL" in x][:12], "direct shader ran": MARK in t}; log("ops", on, r)
        if rc or (MARK in t) != (on == "1"):
            ST["void"].append("ops switch %s rc=%s marker %s" % (on, rc, MARK in t))
    fa.save()


def oper(W, d, m, plan=(("2048,8192,16384", 16384),), hd="512", dev="Vulkan0", dry=False):
    exe = V.tool(d, "fa_ref"); wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); tx = os.path.join(W, "oper.txt"); out = ST.setdefault("oper", {}).setdefault("g26", {})
    with open(tx, "w", encoding="utf-8", newline="\n") as f:
        for i in range(60):
            f.write("<|turn>user\nSummarise this text in three paragraphs.\n\n%s<turn|>\n<|turn>model\n%s<turn|>\n" % (wiki[9000 * i:9000 * i + 5000], wiki[9000 * i + 5000:9000 * i + 9000]))
    for targets, n in plan:
        dm = os.path.join(W, "ops.bin"); rc, t = fa.cap([exe, "dump", m, tx, "f16", dm, str(n), hd, targets], "oper.log", fa.env(d, "0"), 5400); arms = []
        if rc or (MARK in t):
            ST["void"].append("dump rc=%s marker %s %s" % (rc, MARK in t, t[-300:])); return
        log("captured %.2f GB" % (os.path.getsize(dm) / 1e9))
        for name, dv, on in (("stock", dev, "0"), ("direct", dev, "1"), ("stock again", dev, "0"), ("CPU fp32", "CPU", "0")):
            o = os.path.join(W, "o_%s.bin" % name.replace(" ", "_")); rc, t = fa.cap([exe, "run", dv, dm, o], "oper.log", fa.env(d, on)); arms.append((name, o))
            if rc or (not dry and (MARK in t) != (name == "direct")):
                ST["void"].append("run %s rc=%s marker %s" % (name, rc, MARK in t))
            if rc:
                return
        raw = {k: open(o, "rb").read() for k, o in arms[:3]}; ST["same bytes"] = {"stock, stock again": raw["stock"] == raw["stock again"], "stock, direct": raw["stock"] == raw["direct"]}; log("same bytes", ST["same bytes"])
        if not dry and raw["stock"] == raw["direct"]:
            ST["void"].append("stock and direct gave the same bytes: one shader ran twice")
        rc, t = fa.cap([exe, "cmp", dm] + ["%s=%s" % x for x in arms], "oper.log", fa.env(d, "0"), 7200); g = collections.defaultdict(list)
        if rc:
            ST["void"].append("cmp rc=%s %s" % (rc, t[-300:])); return
        r = out["head %s kv f16" % hd] = {"ops": sorted({x.split(" weight")[0].split(" ", 2)[2] for x in t.splitlines() if x.startswith("OP ")}), "median": {}, "per op": {}}
        for x in t.splitlines():
            if x.startswith("RESULT "):
                q = [y.strip() for y in x[7:].split("|")]; v = [float(y.split()[-1]) for y in q[2:]]; g[int(q[0].split("/")[-1]), q[1]].append(v); r["per op"]["%s | %s" % (q[0], q[1])] = v
        for (nk, a), v in sorted(g.items()):
            c = list(zip(*v)); k = "n_kv %d | %s" % (nk, a); r["median"][k] = "%d ops, gain %+.2e, signed %+.2e (largest %+.2e), toward zero %+.2e, rms %.3e (worst op %.3e), max %.2e, token-mean ratio %.1f" % (
                len(v), S.median(c[0]), S.median(c[1]), max(c[1], key=abs), S.median(c[2]), S.median(c[3]), max(c[3]), max(c[4]), S.median(c[5])); log("oper", k, r["median"][k])
        for o in [dm] + [o for _, o in arms]:
            os.remove(o)
    fa.save()


def kld(W, d, q4, q8, f, shapes=((8192, 4), (16384, 2)), dry=False):
    out = ST.setdefault("kld2", {}).setdefault("g26", {}); G, C = ["-ngl", "99"], ["-dev", "none", "-ngl", "0", "--no-op-offload", "-t", "16"]; bf, dump = os.path.join(W, "ref.bin"), os.path.join(W, "dump.bin")
    for ctx, chunks in shapes:
        for rn, rg, ron in (("Q8_0 on the CPU", C, "0"), ("Q8_0 stock shader", G, "0"), ("Q8_0 direct shader", G, "1"))[:None if ctx == shapes[0][0] else 1]:
            base = None; full = rg is C
            for name, on, ub in [("REF", ron, 512), ("stock", "0", 512), ("direct", "1", 512)] + ([("stock again", "0", 512), ("stock ub256", "0", 256), ("stock ub384", "0", 384), ("direct ub256", "1", 256)] if full else []):
                ref = name == "REF"; os.path.exists(dump) and os.remove(dump)
                c = [V.tool(d, "llama-perplexity"), "-m", q8 if ref else q4, "-fa", "on", "-f", f, "-c", str(ctx), "-b", "2048", "-ub", str(ub), "--chunks", str(chunks), "--kl-divergence-base", bf, "-lv", "4"] + (rg if ref else G)
                for _ in range(3):
                    rc, t = fa.cap(c + ([] if ref else ["--kl-divergence"]), "kld.log", fa.env(d, on, PPL_SPECIAL="1", KLD_DUMP=dump), 7200)
                    if rc or ref or re.search(r"Mean\s+KLD:", t):
                        break
                g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
                num = r"\s*(-?[\d.]+ \S+ +[\d.]+)"; r = out["c %d | %s | %s" % (ctx, rn, name)] = {"rc": rc, "ln ppl ratio": g(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:" + num), "mean": g(r"Mean\s+KLD:" + num), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "direct ran": MARK in t}
                if not dry and (MARK in t) != (on == "1" and not (ref and full)):
                    ST["void"].append("kld %s %s %s: marker %s" % (ctx, rn, name, MARK in t))
                if not ref and os.path.exists(dump):
                    v = array.array("f"); v.frombytes(open(dump, "rb").read())
                    if name == "stock":
                        base = v
                    elif base is not None:  # paired per token with stock, blocks of 64 tokens, 95% interval
                        df = [sum(v[i:i + 64]) / 64 - sum(base[i:i + 64]) / 64 for i in range(0, len(v) - 63, 64)]; rng = random.Random(1); bs = sorted(sum(rng.choices(df, k=len(df))) / len(df) for _ in range(2000))
                        r["KLD minus stock"] = "%+.6f [%+.6f, %+.6f]" % (sum(df) / len(df), bs[50], bs[1949])
                log("kld", ctx, rn, name, r); fa.save()
                if rc or (not ref and r["mean"] is None):
                    ST["void"].append("kld %s %s %s rc=%s" % (ctx, rn, name, rc))
                    if ref:
                        break
            os.path.exists(bf) and os.remove(bf)


def bench(d, m, rounds=3):
    """prompt and decode speed, stock / direct / stock again, order rotated; needs the exclusive slot"""
    got = ST["bench"].setdefault("g26 kv f16", {}); arms = [("off", "0"), ("on", "1"), ("off_aa", "0")]
    for on in ("0", "1"):  # which shader runs, untimed: llama-bench only logs with -v
        rc, t = fa.cap([V.tool(d, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-p", "2048", "-n", "0", "-r", "1", "-v"], "bench_marker.log", fa.env(d, on), 3600); log("bench switch", on, "direct shader ran:", MARK in t)
        if rc or (MARK in t) != (on == "1"):
            ST["void"].append("bench marker switch %s rc=%s %s" % (on, rc, MARK in t))
    for rd in range(rounds):
        for i in range(3):
            name, on = arms[(i + rd) % 3]
            for sh in (["-p", "2048,8192,16384", "-n", "64", "-d", "0"], ["-p", "2048", "-n", "64", "-d", "16384"]):
                rc, t = fa.cap([V.tool(d, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-ctk", "f16", "-ctv", "f16", "-r", "2", "-o", "jsonl"] + sh, "bench.log", fa.env(d, on), 3600); n = 0
                for ln in t.splitlines():
                    if ln.startswith("{"):
                        j = json.loads(ln); n += 1; k = ("pp%d" % j["n_prompt"] if j["n_prompt"] else "tg%d" % j["n_gen"]) + " @ %d" % j["n_depth"]; got.setdefault(k, {}).setdefault(name, []).append(round(j["avg_ts"], 2))
                if rc or n != (4 if sh[-1] == "0" else 2):
                    ST["void"].append("bench %s %s rc=%s rows=%d" % (name, sh, rc, n))
        log("bench round", rd, json.dumps(got)); fa.save()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--patch", default="v.patch"); ap.add_argument("--phases", default="ops,oper,kld"); a = ap.parse_args(); ph = a.phases.split(","); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); paths = {}; rp, rev, fs = fa.HF["g26"]

    def dl():
        for q, (f, sha, n) in fs.items():
            if q == "q8" and "kld" not in ph:
                continue
            p = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (rp, rev, f), p, sha, n); log("model", msg)
            if ok:
                paths[q] = p
    th = threading.Thread(target=dl, daemon=True); th.start()
    try:
        d = build(W, a.patch)
        if d:
            "ops" in ph and ops(d); th.join()
            if len(paths) < (2 if "kld" in ph else 1):
                ST["void"].append("download")
            else:
                "bench" in ph and bench(d, paths["q4"]); "oper" in ph and oper(W, d, paths["q4"]); fa.summary()
            if "kld" in ph and len(paths) == 2:
                f = fa.chat_corpus(d, paths["q4"], "g26"); b = open(f, "rb").read().replace(b"\r\n", b"\n"); open(f, "wb").write(b); kld(W, d, paths["q4"], paths["q8"], f)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    fa.summary(); return 0


if __name__ == "__main__":
    sys.exit(main())
