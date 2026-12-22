#!/usr/bin/env python3
"""r385 pin: value sum of the tile attention kernel in fp32 across KV tiles, gfx1151, exclusive runner.
b13559 (commit checked) + pin.patch; the base library is the same tree with the kernel files of b13559. Arms: base, pin, pin with the old sum switched on, base again."""
import argparse, collections, glob, hashlib, json, os, re, shutil, statistics as S, subprocess, sys, threading, time, traceback
import vks as V
import fa
HERE = fa.HERE; log = V.log; SW = "GGML_CUDA_FA_TILE_FP16_SUM"; ST = {"void": [], "warn": [], "sum test": {}, "ops": {}, "fp64": {}, "time": {}, "bench": {}, "studio": {}, "lists": {}, "kld2": {}}
fa.ST.update(void=ST["void"], warn=ST["warn"], kld2=ST["kld2"])
ARMS = [("base", "base", None), ("pin", "pin", None), ("pin, one query in fp32 too", "all", None), ("base again", "base", None)]
TESTS = [("base", "base", None), ("pin", "pin", None), ("pin, old sum", "pin", "1")]
ONE_Q = "    return ncols1 > 1 || ncols2 > 8 || use_sparse;\n"


def save():
    json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1)


def env(d, sw=None, **k):
    e = V.arm_env(d, "OFF", k); e.pop("GGML_VK_SITU", None); e.pop(SW, None)
    if sw is not None:
        e[SW] = sw
    return e


def count_patch(Sd):
    """test only, both builds: count the calls the tile kernel served, by how the KV cells are picked"""
    p = os.path.join(Sd, "ggml/src/ggml-cuda/fattn-tile.cuh"); q = open(p).read(); a = "    constexpr size_t nbytes_shared = 0;\n"; b = "        if (ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, DKQ, DV)) {\n"; assert q.count(a) == 1 and q.count(b) == 1
    q = q.replace(a, a + """    static struct cnt { long all = 0, sparse = 0, rows = 0; ~cnt() { if (all) { fprintf(stderr, "FA_COUNT tile head %d %s: calls %ld, prompt batches %ld, sparse %ld, row list %ld\\n", DKQ, ggml_type_name(type_K), all, prompt, sparse, rows); } } long prompt = 0; } fa_cnt;
    fa_cnt.all++; fa_cnt.prompt += dst->src[0]->ne[1] > 8; fa_cnt.rows += dst->src[5] != nullptr;
""").replace(b, b + "            fa_cnt.sparse++;\n"); open(p, "w").write(q)


def cnt(t):
    c = collections.Counter()
    for h, k, a, p, x, z in re.findall(r"FA_COUNT tile head (\d+) (\w+): calls (\d+), prompt batches (\d+), sparse (\d+), row list (\d+)", t):
        for n, v in (("calls", a), ("prompt batches", p), ("sparse", x), ("row list", z)):
            c["head %s %s" % (h, n)] += int(v)
    return dict(c)


def swap(Bd, src, dst):
    shutil.copytree(src, dst, symlinks=True)
    for f in glob.glob(os.path.join(Bd, "bin", "libggml-hip.so*")):
        q = os.path.join(dst, os.path.basename(f)); os.path.lexists(q) and os.remove(q); shutil.copy2(f, q, follow_symlinks=False)


def build(W):
    Sd, Bd = os.path.join(W, "llama_src"), os.path.join(W, "build")
    for _ in range(3):
        if not subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", fa.TAG, "https://github.com/ggml-org/llama.cpp", Sd], timeout=1800).returncode:
            break
        shutil.rmtree(Sd, ignore_errors=True); time.sleep(20)
    head = subprocess.run(["git", "-C", Sd, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != fa.COMMIT or V.run(["git", "-C", Sd, "apply", os.path.join(HERE, "pin.patch")], os.path.join(V.OUT, "patch.log")):
        ST["void"].append("source %r or patch" % head); return None
    P = os.path.join(Sd, "tools/perplexity/perplexity.cpp"); q = open(P).read(); a, b = "common_tokenize(ctx, params.prompt, true);", "    std::sort(kld_values.begin(), kld_values.end());"; assert q.count(a) == 2 and q.count(b) == 1
    q = q.replace(a, 'common_tokenize(ctx, params.prompt, true, getenv("PPL_SPECIAL") != nullptr);').replace(b, '    if (const char * f = getenv("KLD_DUMP")) { FILE * o = fopen(f, "wb"); fwrite(kld_values.data(), 4, kld_values.size(), o); fclose(o); }\n' + b)
    for a, b, n in fa.PPL:
        assert q.count(a) == n, a; q = q.replace(a, b)
    open(P, "w").write(q); count_patch(Sd)
    C = "/opt/rocm/lib/llvm/bin/clang"; j = ["-j", str(os.cpu_count() or 16)]
    fl = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF", "-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151;gfx1201", "-DGGML_HIP_ROCWMMA_FATTN=OFF",
          "-DCMAKE_PREFIX_PATH=/opt/rocm", "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++", "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]; t = time.time()
    if V.run(["cmake", "-S", Sd, "-B", Bd] + fl, os.path.join(V.OUT, "cmake.log")) or V.run(["cmake", "--build", Bd, "--target", "llama-bench", "llama-perplexity", "llama-server", "test-backend-ops", "test-fattn-sum"] + j, os.path.join(V.OUT, "build.log")):
        ST["void"].append("build failed"); return None
    bins = {"pin": os.path.join(W, "bins", "pin"), "base": os.path.join(W, "bins", "base")}; shutil.copytree(os.path.join(Bd, "bin"), bins["pin"], symlinks=True); log("built pin %.0f s" % (time.time() - t)); t = time.time()
    p = os.path.join(Sd, "ggml/src/ggml-cuda/fattn-tile.cuh"); q = open(p).read(); assert q.count(ONE_Q) == 1; open(p, "w").write(q.replace(ONE_Q, "    return ncols1 >= 1 || ncols2 > 8 || use_sparse;\n"))
    if V.run(["cmake", "--build", Bd, "--target", "ggml-hip"] + j, os.path.join(V.OUT, "build_all.log")):
        ST["void"].append("build of the all-fp32 form failed"); return None
    bins["all"] = os.path.join(W, "bins", "all"); swap(Bd, bins["pin"], bins["all"])
    subprocess.check_call(["git", "-C", Sd, "checkout", "-q", "--", "ggml/src"]); count_patch(Sd)
    if V.run(["cmake", "--build", Bd, "--target", "ggml-hip"] + j, os.path.join(V.OUT, "build_base.log")):
        ST["void"].append("base build failed"); return None
    swap(Bd, bins["pin"], bins["base"])
    h = {k: hashlib.sha256(open(os.path.realpath(os.path.join(d, "libggml-hip.so")), "rb").read()).hexdigest()[:16] for k, d in bins.items()}; ST["libs"] = h; log("built base %.0f s" % (time.time() - t), h)
    if len(set(h.values())) != 3:
        ST["void"].append("two libraries are the same")
    has = {k: SW.encode() in open(os.path.realpath(os.path.join(d, "libggml-hip.so")), "rb").read() for k, d in bins.items()}; log("switch in the library", has)
    if has != {"pin": True, "base": False, "all": True}:
        ST["void"].append("the switch must be in the pin library only: %s" % has)
    cxx = shutil.which("clang++") or shutil.which("g++") or C + "++"
    for d in bins.values():
        if V.run([cxx, "-std=c++17", "-O3", "-march=haswell", "-w", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math", "-I" + Sd + "/include", "-I" + Sd + "/ggml/include", os.path.join(HERE, "fa_ref3.cpp"), "-L" + d, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-o", os.path.join(d, "fa_ref3")], os.path.join(V.OUT, "fa_ref_build.log")):
            ST["void"].append("fa_ref does not build"); return None
    return bins


def cap(c, lf, e, t=3600):
    r = subprocess.run([str(x) for x in c], capture_output=True, text=True, errors="replace", env=e, timeout=t)
    with open(os.path.join(V.OUT, lf), "a", encoding="utf-8") as f:
        f.write("$ %s=%s %s\n%s\n%s\n" % (SW, e.get(SW), " ".join(map(str, c)), r.stdout[-400000:], r.stderr[-20000:]))
    return r.returncode, r.stdout + r.stderr


def tests(bins):
    for n, b, sw in TESTS:
        rc, t = cap([V.tool(bins[b], "test-fattn-sum")], "sum_test.log", env(bins[b], sw)); L = [x for x in t.splitlines() if "rms error" in x or "checked" in x]; ST["sum test"][n] = {"rc": rc, "lines": L}; log("sum test", n, "rc", rc, *("\n    " + x for x in L))
    if [ST["sum test"][n]["rc"] for n in ("base", "pin", "pin, old sum")] != [1, 0, 1]:
        ST["void"].append("the fp64 test is not red / green / red")
    for n, b, sw in TESTS[1:]:
        rc, t = cap([V.tool(bins[b], "test-backend-ops"), "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT"], "ops.log", env(bins[b], sw)); ST["ops"][n] = [rc, (re.findall(r"(\d+/\d+) tests passed", t) or [None])[-1], [x[:300] for x in t.splitlines() if "FAIL" in x][:10]]; log("ops", n, ST["ops"][n])
        if rc:
            ST["void"].append("ops %s rc %s" % (n, rc))
    save()


def wiki_text(W):
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); u, e, a = "<|turn>user\n", "<turn|>\n", "<|turn>model\n"
    open(os.path.join(W, "t.txt"), "w", encoding="utf-8").write("".join("%sSummarise this text in three paragraphs.\n\n%s%s%s%s%s" % (u, wiki[9000*i:9000*i+5000], e, a, wiki[9000*i+5000:9000*i+9000], e) for i in range(60)))


def real(W, bins, key, m):
    tx = os.path.join(W, "t.txt")
    for kv in ("f16", "q8_0"):
        d = os.path.join(W, "ops.bin"); X = os.path.join(bins["base"], "fa_ref3"); rc, t = cap([X, "dump", m, tx, kv, d, "32768", "512", "2048,8192,32768"], "real.log", env(bins["base"]))
        if rc:
            ST["void"].append("dump %s %s %s" % (key, kv, t[-300:])); continue
        got = collections.defaultdict(list)
        for nq in (None, "1"):
            x = {"FA_NQ": nq} if nq else {}
            for rd in range(5):
                for i in range(4):
                    n, b, sw = ARMS[(i + rd) % 4]; rc, t = cap([os.path.join(bins[b], "fa_ref3"), "time", "ROCm0", d, "30" if nq is None else "400"], "time.log", env(bins[b], sw, **x))
                    if rc:
                        ST["void"].append("time %s rc %s" % (n, rc))
                    for k, us in re.findall(r"TIME n_kv (\d+) .*?median ([\d.]+) us", t):
                        got[nq or "512", int(k), n].append(float(us))
            for k in (2048, 8192, 32768):
                z = {n: got[nq or "512", k, n] for n, _, _ in ARMS}; b0 = S.median(z["base"]); ST["time"]["%s kv %s, %s queries, n_kv %d" % (key, kv, nq or "512", k)] = r = {n: ["%.1f us" % S.median(v), "%+.2f%%" % (100 * (S.median(v) / b0 - 1)), v] for n, v in z.items()}; log("time per call", key, kv, nq or 512, k, {n: v[:2] for n, v in r.items()})
            L = []
            for n, b, sw in ARMS[:3] + [("CPU", "base", None)]:
                o = os.path.join(W, "o%d.bin" % len(L)); rc, t = cap([os.path.join(bins[b], "fa_ref3"), "run", "CPU" if n == "CPU" else "ROCm0", d, o], "real.log", env(bins[b], sw, **x)); L.append("%s=%s" % (n.replace(",", ""), o))
                if rc:
                    ST["void"].append("run %s rc %s" % (n, rc))
            same = open(L[0].split("=")[1], "rb").read() == open(L[1].split("=")[1], "rb").read(); ST["fp64"]["%s kv %s, %s queries: the pin gives the bytes of b13559" % (key, kv, nq or 512)] = same
            rc, t = cap([X, "cmp", d] + L, "real.log", env(bins["base"], FA_NOEMU="1", FA_STRIDE="1" if nq else "4", **x)); g = collections.defaultdict(list); RMS = {}
            for y in t.splitlines():
                if y.startswith("RESULT "):
                    q = [z.strip() for z in y[7:].split("|")]; g[int(q[0].split("/")[-1]), q[1]].append([float(z.split()[-1]) for z in q[2:]])
            for (nk, an), v in sorted(g.items()):
                RMS[nk, an] = S.median(list(zip(*v))[3])
                if an == "pin old sum" and abs(RMS[nk, an] / RMS[nk, "base"] - 1) > 0.02:
                    ST["void"].append("the switch does not restore the old error, %s %s %s %d" % (key, kv, nq, nk))
                c = list(zip(*v)); k = "%s kv %s, %s queries, n_kv %d | %s" % (key, kv, nq or 512, nk, an); ST["fp64"][k] = "rms %.4f%%, worst %.3f%%, gain %+.3f%%" % (100 * S.median(c[3]), 100 * max(c[3]), 100 * S.median(c[0])); log("fp64", k, ST["fp64"][k])
            for y in L:
                os.remove(y.split("=")[1])
        rc, t = cap([X, "run", "ROCm0", d, os.path.join(W, "o_list.bin")], "real.log", env(bins["base"], FA_ROWS="broken")); ST["lists"]["%s %s: tile kernel with a row list" % (key, kv)] = "refused by the backend (not supported)" if rc and "not supported" in t else "rc %s" % rc; log("lists", ST["lists"])
        os.remove(d); save()


def studio(W, bins, key, m, rounds, N="16384"):
    """prompt speed with the cache Studio uses: 4 slots, one shared cache, 1 or 4 chats in it; counts the calls the tile kernel served"""
    tx = os.path.join(W, "t.txt")
    for kv in ("f16", "q8_0"):
        for sl in ("1", "4"):
            k = "%s kv %s, 4 slots, shared cache, %s chat(s), prompt %s" % (key, kv, sl, N); g = collections.defaultdict(list); C = {}
            for rd in range(rounds):
                for i in range(4):
                    n, b, sw = ARMS[(i + rd) % 4]; rc, t = cap([os.path.join(bins[b], "fa_ref3"), "pp", m, tx, kv, N, "1"], "studio.log", env(bins[b], sw, FA_SLOTS=sl)); C[n] = cnt(t)
                    if rc or not C[n].get("head 512 prompt batches"):
                        ST["void"].append("studio %s %s rc %s calls %s" % (k, n, rc, C[n]))
                    for a, _ in re.findall(r"PP n \d+ \S+: ([\d.]+) tok/s, first quarter ([\d.]+)", t):
                        g[n].append(float(a))
            b0 = S.median(g["base"] or [1]); ST["studio"][k] = {"tok/s": {n: ["%.1f" % S.median(v), "%+.2f%%" % (100 * (S.median(v) / b0 - 1)), v] for n, v in g.items()}, "calls": C}; log("studio", k, ST["studio"][k]); save()


def kld(W, bins, key, m, plan=((8192, 3), (32768, 1))):
    """KLD against the CPU on the model's own chat answers, unified cache (-kvu)"""
    import array, random
    T = fa.TOPICS2 + fa.TOPICS3; f = fa.chat_corpus(bins["base"], m, key, T + ["common mistakes people make about " + x for x in T] + ["what is still unknown about " + x for x in T]); bf = os.path.join(W, "ref.bin"); out = ST["kld2"].setdefault(key, {})
    A = [("REF", "base", None, 512, "f16"), ("base", "base", None, 512, "f16"), ("pin", "pin", None, 512, "f16"), ("base ub256", "base", None, 256, "f16"), ("pin ub256", "pin", None, 256, "f16"), ("base kv q8_0", "base", None, 512, "q8_0"), ("pin kv q8_0", "pin", None, 512, "q8_0")]
    for ctx, ch in plan:
        K = {}
        for n, b, sw, ub, kv in A:
            ref = n == "REF"; dump = os.path.join(W, "dump.bin"); os.path.exists(dump) and os.remove(dump); t0 = time.time()
            c = [V.tool(bins[b], "llama-perplexity"), "-m", m, "-fa", "on", "-f", f, "-c", str(ctx), "-b", "2048", "-ub", str(ub), "--chunks", str(ch), "-ctk", kv, "-ctv", kv, "-kvu", "--kl-divergence-base", bf] + (["-dev", "none", "-ngl", "0", "--no-op-offload", "-t", "16"] if ref else ["-ngl", "99", "--kl-divergence"])
            rc, t = cap(c, "kld.log", env(bins[b], sw, PPL_SPECIAL="1", KLD_DUMP=dump, PPL_FIRST=str(max(ctx // 2, ctx - 8192))), 9000); g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
            r = out["ctx %d | %s" % (ctx, n)] = {"rc": rc, "s": round(time.time() - t0), "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+ ± +[\d.]+)"), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "calls": cnt(t)}
            if rc or (not ref and (r["mean"] is None or not r["calls"].get("head 512 prompt batches"))):
                ST["void"].append("kld %s %s %s" % (ctx, n, r))
            if not ref and os.path.exists(dump):
                K[n] = array.array("f"); K[n].frombytes(open(dump, "rb").read()); twin = {"pin": "base", "base ub256": "base", "pin ub256": "pin", "pin kv q8_0": "base kv q8_0"}.get(n)
                if twin in K:
                    x, y = K[n], K[twin]; df = [(sum(x[i:i + 64]) - sum(y[i:i + 64])) / 64 for i in range(0, min(len(x), len(y)) - 63, 64)]; rng = random.Random(1); bs = sorted(sum(rng.choices(df, k=len(df))) / len(df) for _ in range(2000)); r["minus " + twin] = "%+.6f [%+.6f, %+.6f]" % (sum(df) / len(df), bs[50], bs[1949])
            log("kld", key, ctx, n, json.dumps(r, ensure_ascii=False)); save()
        os.path.exists(bf) and os.remove(bf)


def kld_long(W, bins, m):
    """Gemma-4-12B at 64K against the CPU, and at 128K against the pin itself (its attention error is 0.01% there; the CPU would take hours). Text: Wikipedia summaries, then the model's own chat answers; only the last 8,192 tokens are scored."""
    import array, random
    wiki_text(W); f = os.path.join(W, "long.txt"); w = open(os.path.join(W, "t.txt"), encoding="utf-8").read(); c = open(os.path.join(HERE, "chat_g12.txt"), encoding="utf-8").read(); pad = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); bf = os.path.join(W, "ref.bin"); out = ST["kld2"].setdefault("g12 long", {})
    CPU = ["-dev", "none", "-ngl", "0", "--no-op-offload", "-t", "16"]
    for ctx, nw, A in ((65536, 130000, [("REF, CPU", None, 512), ("base", "base", 512), ("pin", "pin", 512), ("base ub256", "base", 256), ("pin ub256", "pin", 256)]), (131072, 390000, [("REF, pin", "pin", 512), ("base", "base", 512), ("pin ub256", "pin", 256), ("base ub256", "base", 256)])):
        open(f, "w", encoding="utf-8").write(w[:nw] + c + pad); K = {}  # the tool wants 2 x ctx tokens; chunk 0 ends inside the chat answers
        for n, b, ub in A:
            ref = n.startswith("REF"); d = bins[b or "base"]; dump = os.path.join(W, "dump.bin"); os.path.exists(dump) and os.remove(dump); t0 = time.time()
            rc, t = cap([V.tool(d, "llama-perplexity"), "-m", m, "-fa", "on", "-f", f, "-c", str(ctx), "-b", "2048", "-ub", str(ub), "--chunks", "1", "-ctk", "f16", "-ctv", "f16", "-kvu", "--kl-divergence-base", bf] + (CPU if b is None else ["-ngl", "99"]) + ([] if ref else ["--kl-divergence"]), "kld.log", env(d, None, PPL_SPECIAL="1", KLD_DUMP=dump, PPL_FIRST=str(ctx - 8192)), 12000); g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
            r = out["ctx %d | %s" % (ctx, n)] = {"rc": rc, "s": round(time.time() - t0), "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+ ± +[\d.]+)"), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"), "max": g(r"Maximum KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "calls": cnt(t)}
            if rc or (not ref and r["mean"] is None) or (b and not r["calls"].get("head 512 prompt batches")):
                ST["void"].append("kld long %s %s %s" % (ctx, n, t[-600:]))
            if not ref and os.path.exists(dump):
                K[n] = array.array("f"); K[n].frombytes(open(dump, "rb").read())
                if n != "base" and "base" in K:
                    x, y = K[n], K["base"]; df = [(sum(x[i:i + 64]) - sum(y[i:i + 64])) / 64 for i in range(0, min(len(x), len(y)) - 63, 64)]; rng = random.Random(1); bs = sorted(sum(rng.choices(df, k=len(df))) / len(df) for _ in range(2000)); r["minus base"] = "%+.6f [%+.6f, %+.6f]" % (sum(df) / len(df), bs[50], bs[1949])
            log("kld long", ctx, n, json.dumps(r, ensure_ascii=False)); summary()
        os.path.exists(bf) and os.remove(bf)


def bench(bins, key, m, rounds, t_end):
    for kv in (("f16", "q8_0") if key == "g12" else ("q8_0",)):
        got = ST["bench"].setdefault("%s kv %s" % (key, kv), {})
        for rd in range(rounds):
            if time.time() > t_end:
                ST["warn"].append("bench %s %s stopped after %d rounds" % (key, kv, rd)); break
            for i in range(4):
                n, b, sw = ARMS[(i + rd) % 4]; rc, t = cap([V.tool(bins[b], "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-ctk", kv, "-ctv", kv, "-p", "8192,16384", "-n", "64", "-r", "2", "-o", "jsonl"], "bench.log", env(bins[b], sw))
                if rc:
                    ST["void"].append("bench %s rc %s" % (n, rc))
                for x in t.splitlines():
                    if x.startswith("{"):
                        q = json.loads(x); got.setdefault("prompt %d" % q["n_prompt"] if q["n_prompt"] else "decode", {}).setdefault(n, []).append(round(q["avg_ts"], 2))
                log("bench", key, kv, rd, n, {k: v.get(n, [None])[-1] for k, v in got.items()}); save()


def summary():
    L = ["# Tile attention kernel, fp32 value sum across KV tiles, gfx1151 exclusive", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "libraries: %s" % ST.get("libs"), "", "## fp64 test"]
    for n, d in ST["sum test"].items():
        L += ["%s: exit %s" % (n, d["rc"])] + ["- " + x for x in d["lines"]]
    L += ["", "## Op tests"] + ["- %s: %s" % x for x in ST["ops"].items()] + ["", "## Real tensors against fp64, head 512"] + ["- %s: %s" % x for x in ST["fp64"].items()] + ["", "## Time per call, head 512"] + ["- %s: %s" % (k, "; ".join("%s %s (%s)" % (n, v[0], v[1]) for n, v in r.items())) for k, r in ST["time"].items()]
    L += ["", "## Row lists"] + ["- %s: %s" % x for x in ST["lists"].items()] + ["", "## Prompt speed with Studio's cache (tok/s) and the calls the tile kernel served"]
    for k, d in ST["studio"].items():
        L += ["- %s: %s" % (k, "; ".join("%s %s (%s) %s" % (n, v[0], v[1], v[2]) for n, v in d["tok/s"].items()))] + ["  - calls %s: %s" % x for x in d["calls"].items()]
    L += ["", "## KLD against the CPU"] + ["- %s %s: %s" % (k, a, json.dumps(b, ensure_ascii=False)) for k, d in ST["kld2"].items() for a, b in d.items()]
    for k, d in ST["bench"].items():
        L += ["", "## llama-bench %s (median tok/s, against base)" % k]
        for t, a in d.items():
            if "base" in a:
                b = S.median(a["base"]); L.append("- %s: %s" % (t, "; ".join("%s %.2f (%+.2f%%) %s" % (n, S.median(v), 100 * (S.median(v) / b - 1), v) for n, v in a.items())))
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True); save()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--budget-min", type=float, default=110); ap.add_argument("--phases", default="tests,real,studio,bench"); ap.add_argument("--dry"); ap.add_argument("--dry-gguf"); a = ap.parse_args()
    W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); t_end = time.time() + a.budget_min * 60; P, R = {}, {k: threading.Event() for k in (("g12",) if a.phases == "long" else ("g12", "g26"))}

    def dl():
        for k in R:
            repo, rev, fs = fa.HF[k]; f, sha, n = fs["q4"]; dst = os.path.join(W, "m", k, f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), dst, sha, n); log("model", msg)
            if ok:
                P[k] = dst
            R[k].set()
    th = threading.Thread(target=dl, daemon=True); th.start()
    try:
        bins = build(W)
        if bins:
            th.join(); "tests" in a.phases and tests(bins)  # downloads end before anything is timed
            for k in R:
                if k not in P:
                    ST["void"].append("download " + k); continue
                wiki_text(W)
                if k == "g12" and "real" in a.phases:
                    real(W, bins, k, P[k])
                if "studio" in a.phases:
                    studio(W, bins, k, P[k], max(1, a.rounds))
                if "bench" in a.phases:
                    bench(bins, k, P[k], a.rounds, t_end)
                if k == "g12" and "long" in a.phases:
                    kld_long(W, bins, P[k])
                if k == "g12" and "kld" in a.phases:
                    kld(W, bins, k, P[k])
                summary()
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    summary(); return 0


if __name__ == "__main__":
    sys.exit(main())
