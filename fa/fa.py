#!/usr/bin/env python3
"""fa.py: head sizes above 256 on the WMMA flash attention kernel (GGML_HIP_FA_WMMA_512), gfx1151, AMD CI Linux ROCm.
Source = ggml-org/llama.cpp tag b13559 (commit checked) + fa.patch + optime.patch (a per-op timer behind GGML_OPTIME).
Phases: ops (test-backend-ops), rows (op timing of several tile shapes, one libggml-hip per shape), split (kernel time of a prompt),
kld (against the Q8_0 model on the tile kernel), text (greedy), bench (llama-bench, off / on / off). Public models, anonymous, sha256 = LFS oid."""
import argparse, collections, csv, glob, json, os, re, shutil, statistics as S, subprocess, sys, threading, time, traceback, urllib.request
import concurrent.futures as cf
import vks as V

HERE = os.path.dirname(os.path.abspath(__file__))
TAG, COMMIT = "b13559", "6a72ead8115d17ffe8d37bd32d49cd1135548f96"
SW = "GGML_HIP_FA_WMMA_512"
HF = {"g26": ("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", {
          "q4": ("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c", 17010980576),
          "q8": ("gemma-4-26B-A4B-it-Q8_0.gguf", "5f7cbd0f4564e84342fc34321a09acb54b1a3da9215124e5bf444baa6dda152c", 26859861728)}),
      "g12": ("unsloth/gemma-4-12b-it-GGUF", "fc034cfff751157913579611efad8462ac1be606", {
          "q4": ("gemma-4-12b-it-UD-Q4_K_XL.gguf", "90fd944d227e9d9b68e7e2c7d5b57b79d4c66ed521b0919fbbd932cf834f6f8e", 7366423360),
          "q8": ("gemma-4-12b-it-Q8_0.gguf", "f20e7ff1be28c283eeeb18fc895733791c56a5851d5cd3fe9691b7f7d12afa72", 12669647680)})}
# tile shapes of the 32-column head 512 kernel: threads, occupancy, rows, K pairs, V pairs, combine, stages, Q in registers
VAR = {**{"b%d" % n: ["GGML_HIP_FA_VKQ_CELLS %d" % n] for n in (128, 256, 512, 1024)}, "f32": ["GGML_HIP_FA_VKQ_F32 1"], "exact": ["GGML_FA_EXACT_SHIFT"], "f32x": ["GGML_HIP_FA_VKQ_F32 1", "GGML_FA_EXACT_SHIFT"], "t32": ["GGML_FA_TILE_F32"],
       "blk": ["GGML_HIP_FA_VKQ_BLK 1"], "t_acc": ["GGML_FA_TILE_ACC 1"], "t_blk": ["GGML_FA_TILE_ACC 2"], "t_kah": ["GGML_FA_TILE_ACC 3"]}  # test only (f32.patch): WMMA with an fp32 value sum, exact 1/8 weight shift, both; the tile kernel in fp32
TILE = lambda n: {SW: "0", "FA_TEST_TILE": "1"} if n[0] == "t" else {SW: "1"}  # noqa: E731
ROWS = {"ship": "128, 1, 32, 64, 32, 64, 1, false", "stock": "128, 2, 32, 128, 128, 128, 1, true", "q_reg64": "128, 2, 32, 128, 128, 64, 1, true",
        "k32": "128, 1, 32, 32, 32, 32, 1, false", "v64": "128, 1, 32, 64, 64, 64, 1, false", "c32": "128, 1, 32, 64, 64, 32, 1, false"}
HF["q35"] = ("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", {"q4": ("Qwen3.5-9B-UD-Q4_K_XL.gguf", "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293", 5966095584)})
# op check: (head size, n_kv captured, prompt tokens). Head 256 is the WMMA path every release uses: full context in Qwen, a sliding window in Gemma 4
OPS_AT = {"q35": [(256, "2048,8192,32768,65536", 65536)], "g12": [(512, "2048,8192,32768", 32768), (512, "131072", 131072)], "g26": [(512, "2048,8192,32768", 32768), (256, "1024,1536,2048", 4096)]}
TARGETS = ["llama-bench", "llama-perplexity", "llama-completion", "llama-server", "test-backend-ops", "test-fa-wmma512"]
log = V.log; ST = {"void": [], "warn": [], "ops": {}, "rows": {}, "split": {}, "kld": {}, "text": {}, "bench": {}}


def save():
    json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1)


def env(d, on, **kw):
    e = V.arm_env(d, "OFF", {SW: on, **kw}); e.pop("GGML_VK_SITU", None); return e


def cap(cmd, lf, e, timeout=2400):
    p = os.path.join(V.OUT, lf); a = os.path.getsize(p) if os.path.exists(p) else 0
    rc = V.run(cmd, p, env=e, timeout=timeout)
    with open(p, encoding="utf-8", errors="replace") as f:
        f.seek(a); return rc, f.read()


PPL = [("logits.reserve(size_t(n_ctx) * n_vocab);", "logits.reserve(size_t(n_ctx - ppl_first(n_ctx)) * n_vocab);", 2), ("log_probs.resize(size_t(n_ctx) * nv);", "log_probs.resize(size_t(n_ctx - ppl_first(n_ctx)) * nv);", 1),
       ("n_ctx/2", "ppl_first(n_ctx)", 5), ("struct results_perplexity {", 'static int ppl_first(int n) { const char * e = getenv("PPL_FIRST"); return e ? atoi(e) : n/2; }\n\nstruct results_perplexity {', 1)]


def set_switches(Dd, orig, defs):
    """compile-time switches of a variant: defined in the header that every kernel file includes first, and every header that tests a switch
    gets a marker string with the value it sees there. Returns the strings the library must hold."""
    want = []
    for f, t in orig.items():
        q = t
        if f == "common-arch.cuh":
            i = t.index("#pragma once") + len("#pragma once\n"); q = t[:i] + "".join("#define %s\n" % x for x in defs) + t[i:]
        for x in defs:
            m, v = (x.split() + [""])[:2]
            if re.search(r"^\s*#\s*(?:el)?if.*\b%s\b" % m, t, re.M):
                k = "%s_%s" % (re.sub(r"\W", "_", f), m); q += '\n#define FA_STR2_%s(x) #x\n#define FA_STR_%s(x) FA_STR2_%s(x)\n__attribute__((used)) static const char fa_marker_%s[] = "FA_SWITCH %s %s=" FA_STR_%s(%s) ";";\n' % (k, k, k, k, f, m, k, m); want.append("FA_SWITCH %s %s=%s;" % (f, m, v))
        p = os.path.join(Dd, f)
        if open(p).read() != q:
            open(p, "w").write(q)
    return want


def build(W, rows):
    Sd = os.path.join(W, "llama_src"); Bd = os.path.join(W, "build")
    for _ in range(3):
        c = subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", TAG, "https://github.com/ggml-org/llama.cpp", Sd], capture_output=True, text=True, timeout=1800)
        if not c.returncode:
            break
        shutil.rmtree(Sd, ignore_errors=True); time.sleep(20)
    head = subprocess.run(["git", "-C", Sd, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        ST["void"].append("source commit %r" % head); return None
    for p in ("fa.patch", "f32.patch", "optime.patch"):
        if V.run(["git", "-C", Sd, "apply", os.path.join(HERE, p)], os.path.join(V.OUT, "patch.log")):
            ST["void"].append(p + " does not apply"); return None
    P = os.path.join(Sd, "tools/perplexity/perplexity.cpp"); q = open(P).read()  # test tool only: read the chat markers as tokens, keep the per-token KLD
    a, b = "common_tokenize(ctx, params.prompt, true);", "    std::sort(kld_values.begin(), kld_values.end());"; assert q.count(a) == 2 and q.count(b) == 1
    q = q.replace(a, 'common_tokenize(ctx, params.prompt, true, getenv("PPL_SPECIAL") != nullptr);')
    q = q.replace(b, '    if (const char * f = getenv("KLD_DUMP")) { FILE * o = fopen(f, "wb"); fwrite(kld_values.data(), 4, kld_values.size(), o); fclose(o); }\n' + b)
    for a, b, n in PPL:  # PPL_FIRST=N scores tokens N.. of each chunk only (the end of a long context) and sizes the buffers for them
        assert q.count(a) == n, a; q = q.replace(a, b)
    open(P, "w").write(q)
    P = os.path.join(Sd, "ggml/src/ggml-cuda/fattn.cu"); q = open(P).read(); a = "    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256)"; assert q.count(a) == 1  # test only: FA_TEST_TILE=1 keeps heads up to 256 on the tile kernel
    open(P, "w").write(q.replace(a, "    if (getenv(\"FA_TEST_TILE\") != nullptr && Q->ne[1] > 8) { return tile_kernel; }\n" + a))
    C = "/opt/rocm/lib/llvm/bin/clang"
    fl = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF",
          "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF", "-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DCMAKE_PREFIX_PATH=/opt/rocm", "-DCMAKE_C_COMPILER=" + C,
          "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++", "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    t = time.time(); j = ["-j", str(os.cpu_count() or 16)]
    if V.run(["cmake", "-S", Sd, "-B", Bd] + fl, os.path.join(V.OUT, "cmake.log")) or V.run(["cmake", "--build", Bd, "--target"] + TARGETS + j, os.path.join(V.OUT, "build.log")):
        ST["void"].append("build failed"); return None
    bins = {"ship": os.path.join(W, "bins", "ship")}; shutil.copytree(os.path.join(Bd, "bin"), bins["ship"], symlinks=True); log("built ship %.0f s" % (time.time() - t))
    H = os.path.join(Sd, "ggml/src/ggml-cuda/fattn-wmma512.cuh"); src = open(H).read(); line = "return ggml_fa_wmma512_row{%s};" % ROWS["ship"]
    assert src.count(line) == 1, src.count(line)
    Dd = os.path.join(Sd, "ggml/src/ggml-cuda"); orig = {f: open(os.path.join(Dd, f)).read() for f in sorted(os.listdir(Dd)) if f.endswith((".cuh", ".h"))}; orig.pop("fattn-wmma512.cuh")
    for r in rows:
        if r == "ship":
            continue
        t = time.time(); open(H, "w").write(src.replace(line, "return ggml_fa_wmma512_row{%s};" % ROWS.get(r, ROWS["ship"])))
        want = set_switches(Dd, orig, VAR.get(r, []))
        if r in VAR and not want:
            ST["void"].append("no header tests the switch of row %s" % r)
        if V.run(["cmake", "--build", Bd, "--target", "ggml-hip"] + j, os.path.join(V.OUT, "build_%s.log" % r)):
            ST["warn"].append("row %s does not build" % r); continue
        d = bins[r] = os.path.join(W, "bins", r); shutil.copytree(bins["ship"], d, symlinks=True)
        for f in glob.glob(os.path.join(Bd, "bin", "libggml-hip.so*")):
            q = os.path.join(d, os.path.basename(f)); os.path.lexists(q) and os.remove(q); shutil.copy2(f, q, follow_symlinks=False)
        lib = os.path.realpath(os.path.join(d, "libggml-hip.so")); blob = open(lib, "rb").read(); miss = [x for x in want if x.encode() not in blob]  # the switch must be in the compiled object, in every file that tests it
        if miss or blob == open(os.path.realpath(os.path.join(bins["ship"], "libggml-hip.so")), "rb").read():
            ST["void"].append("row %s: the switch is not in the library: %s" % (r, miss or "same bytes as ship")); bins.pop(r); continue
        log("built", r, "%.0f s" % (time.time() - t), "switch in the library:", want)
    return bins


def ops(d):
    tb = V.tool(d, "test-backend-ops")
    rc, t = cap([V.tool(d, "test-fa-wmma512")], "cputest.log", env(d, "1")); ST["ops"]["cpu test"] = [rc, t.strip().splitlines()[-1]]
    for name, on, flt in (("all heads, switch 1", "1", None), ("all heads, switch 0", "0", None), ("heads 512 / 576, unset", None, "hsk=5(12|76)")):
        e = env(d, on or "0")
        if on is None:
            e.pop(SW)
        rc, t = cap([tb, "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT"] + (["-p", flt] if flt else []), "ops_%s.log" % (on or "unset"), e)
        big = [x for x in t.splitlines() if re.search(r"hsk=5(12|76)", x)]
        ST["ops"][name] = {"rc": rc, "passed": (re.findall(r"(\d+/\d+) tests passed", t) or [None])[-1], "heads 512/576 OK": sum(": " in x and "OK" in x for x in big), "FAIL": [x[:300] for x in t.splitlines() if "FAIL" in x][:12],
                           "launches >=": max([int(x) for x in re.findall(r"WMMA_512 launch (\d+)", t)] or [0])}
        log("ops", name, json.dumps(ST["ops"][name])[:900])
        if rc:
            ST["void"].append("ops %s rc=%s" % (name, rc))
    save()


def rows(bins, rounds=3):
    arms = [("tile", "ship", "0")] + [(r, r, "1") for r in bins] + [("tile_aa", "ship", "0")]; got = collections.defaultdict(list)
    for rd in range(rounds):
        for i in range(len(arms)):
            name, b, on = arms[(i + rd) % len(arms)]
            rc, t = cap([V.tool(bins[b], "test-backend-ops"), "perf", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT", "-p", "hsk=(512|256),hsv=(512|256).*kv=8192,nb=512"], "perf_%s.log" % name, env(bins[b], on, **TILE(name)))
            for m in re.finditer(r"hsk=(\d+)[^\n]*?nh=(\d+),nr23=\[(\d+),1\][^\n]*type_K=(\w+)[^\n]*?([\d.]+) us/run", re.sub(r"\x1b\[[0-9;]*m", "", t)):
                got[name, ("" if m[1] == "512" else "head 256 ") + "gqa%s %s" % (m[3], m[4])].append(float(m[5]))
    for (n, c), v in got.items():
        ST["rows"].setdefault(c, {})[n] = [round(S.median(v), 1), [round(x, 1) for x in v]]
    for c, d in ST["rows"].items():
        log("rows", c, {n: "%.0f us (%.2fx)" % (v[0], d["tile"][0] / v[0]) for n, v in d.items()})
    save(); d = ST["rows"].get("gqa8 f16") or {}
    best = min((n for n in d if not n.startswith("tile") and n not in VAR), key=lambda n: d[n][0], default="ship")
    ST["best"] = best if best != "ship" and d[best][0] < 0.98 * d["ship"][0] else "ship"; log("row used from here:", ST["best"])


def rocprof(W):
    c = [shutil.which("rocprofv3")] + sorted(glob.glob("/opt/rocm*/bin/rocprofv3")); r = next((x for x in c if x and os.path.exists(x)), None)
    if r:
        return r, {}
    try:  # the tool alone, unpacked into the work folder from AMD's package server, same version as the runtime
        ver = next(open(f).read().strip() for f in glob.glob("/opt/rocm*/.info/version")).split("-")[0]; ost = re.search(r'VERSION_ID="([\d.]+)"', open("/etc/os-release").read())[1]
        root = os.path.join(W, "rp"); os.makedirs(root, exist_ok=True); log("rocm", ver, ost)
        for base in (ver, ver[:-2] if ver.endswith(".0") else ver):
            for pk in ("r/rocprofiler-sdk", "h/hsa-amd-aqlprofile", "r/rocprofiler-sdk-rocpd", "r/rocprofiler-sdk-roctx"):
                u = "https://repo.radeon.com/rocm/apt/%s/pool/main/%s/" % (base, pk)
                try:
                    ix = urllib.request.urlopen(u, timeout=60).read().decode()
                except Exception as e:  # noqa: BLE001
                    log("no", u, e); continue
                for deb in re.findall(r'href="([^"]*%s_amd64\.deb)"' % re.escape(ost), ix)[:1]:
                    urllib.request.urlretrieve(u + deb, os.path.join(root, deb)); subprocess.check_call(["dpkg", "-x", os.path.join(root, deb), root]); log("unpacked", deb)
            q = glob.glob(root + "/opt/rocm*/bin/rocprofv3")
            if q:
                return q[0], {"LD_LIBRARY_PATH": os.path.join(os.path.dirname(os.path.dirname(q[0])), "lib")}
    except Exception:  # noqa: BLE001
        log("rocprofv3:", traceback.format_exc()[-800:])
    return None, {}


def split(W, bins, key, m):
    b = bins[ST["best"]]; out = ST["split"].setdefault(key, {}); rp, rpe = ST.setdefault("_rp", rocprof(W)); LB = [V.tool(b, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-n", "0", "-r", "1", "--no-warmup"]
    for n in (8192, 16384):
        for arm, on in (("tile", "0"), ("wmma", "1")):
            rc, t = cap(LB + ["-p", str(n)], "optime_%s.log" % key, env(b, on, GGML_OPTIME="1", GGML_CUDA_DISABLE_GRAPHS="1"))
            k = {x[0]: (float(x[1]) / 1e3, int(x[2])) for x in re.findall(r"OPTIME (\S+) ([\d.]+) us (\d+)", t)}; tot = sum(v[0] for v in k.values())
            fa = sum(v[0] for a, v in k.items() if a.startswith("FLASH_ATTN_EXT_D512"))
            out["timer p%d %s" % (n, arm)] = {"rc": rc, "total ms": round(tot), "head 512 ms": round(fa, 1), "share %": round(100 * fa / tot, 2) if tot else None, "top": {a: [round(v[0]), v[1]] for a, v in sorted(k.items(), key=lambda x: -x[1][0])[:9]}}
            log("split timer", key, n, arm, json.dumps(out["timer p%d %s" % (n, arm)])[:600])
            if rc or not tot:
                ST["void"].append("split timer %s p%d %s rc=%s" % (key, n, arm, rc))
            if not rp:
                continue
            d = os.path.join(W, "rpo_%s_%d_%s" % (key, n, arm)); shutil.rmtree(d, ignore_errors=True); e = env(b, on)
            if rpe:
                e["LD_LIBRARY_PATH"] += ":" + rpe["LD_LIBRARY_PATH"]
            rc, t = cap([rp, "--kernel-trace", "--stats", "--output-format", "csv", "-d", d, "-o", "run", "--"] + LB + ["-p", str(n)], "rocprof_%s.log" % key, e); ks = collections.defaultdict(lambda: [0.0, 0])
            for f in glob.glob(d + "/**/*kernel_stats.csv", recursive=True):
                for r in csv.DictReader(open(f, encoding="utf-8", errors="replace")):
                    q = ks[r["Name"].split("(")[0][-150:]]; q[0] += float(next((v for h, v in r.items() if h and h.upper().replace("_", " ").startswith("TOTAL DURATION")), 0) or 0) / 1e6; q[1] += int(float(r.get("CALLS", r.get("Calls", 0)) or 0))
            tot = sum(v[0] for v in ks.values()); fa = sum(v[0] for a, v in ks.items() if re.search(r"flash_attn_(tile|ext_f16)<512, 512", a)); shutil.rmtree(d, ignore_errors=True)
            out["rocprof p%d %s" % (n, arm)] = {"rc": rc, "total ms": round(tot), "head 512 ms": round(fa, 1), "share %": round(100 * fa / tot, 2) if tot else None, "top": {a[:90]: [round(v[0]), v[1]] for a, v in sorted(ks.items(), key=lambda x: -x[1][0])[:9]}}
            log("split rocprof", key, n, arm, json.dumps(out["rocprof p%d %s" % (n, arm)])[:900]); save()
    save()


TOPICS = ["the history of the printing press and its effect on European science", "how a modern CPU executes instructions out of order", "the ecology of coral reefs and the threats they face",
          "the causes and consequences of the 1929 stock market crash", "how vaccines train the immune system", "the design of medieval cathedrals", "the physics of how airplanes fly", "the development of the Roman road network"]


def corpus(d, q8, key):
    s = V.Server(d, q8, ["-ngl", "99", "-c", "32768", "-np", "4", "-fa", "on", "--jinja"], {SW: "0"}, "OFF", "corpus_" + key, 8); f = os.path.join(V.OUT, "corpus_%s.txt" % key)
    try:
        assert s.wait(900), "server for the corpus"

        def ask(i):
            r = V.http("http://127.0.0.1:%d/v1/chat/completions" % V.PORT, {"messages": [{"role": "user", "content": "Write a long, detailed essay of about 2500 words on %s. Use plain prose paragraphs, no lists, no headings." % TOPICS[i]}],
                       "temperature": 0.7, "top_p": 0.95, "seed": 1000 + i, "max_tokens": 3500, "chat_template_kwargs": {"enable_thinking": False}})
            return r["choices"][0]["message"].get("content") or ""
        with cf.ThreadPoolExecutor(4) as ex:
            t = "\n\n".join(ex.map(ask, range(len(TOPICS))))
    finally:
        s.stop()
    open(f, "w", encoding="utf-8").write(t); log("corpus", key, len(t), "chars"); return f


def kld(W, bins, key, q4, q8):
    d = bins["ship"]; b = bins[ST["best"]]; bf = os.path.join(W, "ref.bin"); out = ST["kld"].setdefault(key, {})
    for cname, f, ctx, ch in (("own text", corpus(d, q8, key), 4096, 5), ("wiki", os.path.join(HERE, "wiki.test.raw"), 8192, 3)):
        for name, bd, m, on, ub, kv in (("REF Q8_0 tile", d, q8, "0", 512, "f16"), ("tile", d, q4, "0", 512, "f16"), ("tile ub256", d, q4, "0", 256, "f16"), ("wmma", b, q4, "1", 512, "f16"),
                                        ("tile kv q8_0", d, q4, "0", 512, "q8_0"), ("wmma kv q8_0", b, q4, "1", 512, "q8_0")):
            c = [V.tool(bd, "llama-perplexity"), "-m", m, "-ngl", "99", "-fa", "on", "-f", f, "-c", str(ctx), "-b", "2048", "-ub", str(ub), "--chunks", str(ch), "-ctk", kv, "-ctv", kv, "--kl-divergence-base", bf]
            for _ in range(3):
                rc, t = cap(c + ([] if name.startswith("REF") else ["--kl-divergence"]), "kld_%s.log" % key, env(bd, on))
                if rc or name.startswith("REF") or re.search(r"Mean\s+KLD:", t):
                    break
            g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
            r = out["%s | %s" % (cname, name)] = {"rc": rc, "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+)"), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"),
                                                 "max": g(r"Maximum KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "engaged": "WMMA_512 launch" in t}
            log("kld", key, cname, name, json.dumps(r)); save()
            if rc or (not name.startswith("REF") and r["mean"] is None):
                ST["void"].append("kld %s %s rc=%s" % (key, name, rc))
        os.path.exists(bf) and os.remove(bf)


OLD = ("https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/", "app-b13171-mix-036ab38-linux-x64-rocm-gfx1151.tar.gz", "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b", "llama.cpp-source-b13171-mix-036ab38.tar.gz", "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2")
CXXF = ["-std=c++17", "-O3", "-march=haswell", "-w", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math"]


def release(W, cxx):
    """fa_ref beside our last public release (r14.2), unpacked into the work folder"""
    if "_old" in ST:
        return ST["_old"]
    ST["_old"] = None; D = os.path.join(W, "r142"); os.makedirs(D, exist_ok=True)
    try:
        import hashlib
        for f, h in (OLD[1:3], OLD[3:5]):
            q = os.path.join(D, f); subprocess.check_call(["curl", "-sfL", "--retry", "8", "-o", q, OLD[0] + f]); assert hashlib.sha256(open(q, "rb").read()).hexdigest() == h, f
            os.makedirs(q + ".d"); subprocess.check_call(["tar", "xf", q, "-C", q + ".d"]); os.remove(q)
        lib = [sorted(glob.glob(D + "/**/" + n + "*", recursive=True), key=len)[-1] for n in ("libllama.so", "libggml.so", "libggml-base.so")]; B = os.path.dirname(lib[0]); inc = os.path.dirname(glob.glob(D + "/**/include/llama.h", recursive=True)[0])
        if V.run([cxx] + CXXF + ["-I" + inc, "-I" + os.path.dirname(inc) + "/ggml/include", os.path.join(HERE, "fa_ref.cpp")] + lib + ["-lpthread", "-Wl,-rpath,$ORIGIN", "-Wl,-rpath-link," + B, "-Wl,--allow-shlib-undefined", "-o", B + "/fa_ref"], os.path.join(V.OUT, "fa_ref_build.log")):
            raise RuntimeError("fa_ref does not build")
        ST["_old"] = B; log("r14.2", B, sorted(os.listdir(B))[:40])
    except Exception as e:  # noqa: BLE001
        ST["void"].append("r14.2 arm: %r" % e); log(traceback.format_exc()[-900:])
    return ST["_old"]


def oper(W, bins, key, m, plan=None, dev="ROCm0", inc=None, dry=False):
    """the op alone on tensors of a real prompt: tile and WMMA against an fp64 reference, by context length"""
    d = bins["ship"]; src = inc or os.path.join(W, "llama_src"); exe = os.path.join(W, "fa_ref"); out = ST.setdefault("oper", {}).setdefault(key, {}); cxx = shutil.which("clang++") or shutil.which("g++") or "/opt/rocm/lib/llvm/bin/clang++"
    if V.run([cxx, "-std=c++17", "-O3", "-march=haswell", "-w", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math", "-I" + src + "/include", "-I" + src + "/ggml/include", os.path.join(HERE, "fa_ref.cpp"), "-L" + d, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-o", exe], os.path.join(V.OUT, "fa_ref_build.log")):
        ST["void"].append("fa_ref does not build"); return
    old = None; wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); tx = os.path.join(W, "oper.txt"); u, e, a = ("<|turn>user\n", "<turn|>\n", "<|turn>model\n") if key.startswith("g") else ("<|im_start|>user\n", "<|im_end|>\n", "<|im_start|>assistant\n")
    with open(tx, "w", encoding="utf-8") as f:
        for i in range(140):
            f.write("%sSummarise this text in three paragraphs.\n\n%s%s%s%s%s" % (u, wiki[9000 * i:9000 * i + 5000], e, a, wiki[9000 * i + 5000:9000 * i + 9000], e))
    for hd, targets, n in plan or OPS_AT[key]:
        for kv in ("f16", "q8_0"):
            t0 = time.time(); dm = os.path.join(W, "ops.bin"); rc, t = cap([exe, "dump", m, tx, kv, dm, str(n), str(hd), targets], "oper_%s.log" % key, env(d, "0", **({"FA_MAXOPS": "3"} if n > 1e5 else {})), 7000); arms = []
            if rc:
                ST["void"].append("oper dump %s D%d %s rc=%s %s" % (key, hd, kv, rc, t[-300:])); continue
            log("oper", key, "head", hd, kv, "captured %.1f GB" % (os.path.getsize(dm) / 1e9))
            for name, ev in [(x, TILE(x)) for x in ["tile", "wmma"] + [v for v in bins if v in VAR] + (["r14.2"] if old else []) + ["CPU fp32"]]:
                x = env(bins.get(name, d), "0"); x.update(ev); o = os.path.join(W, "o_%s.bin" % name.replace(" ", "_")); cmd = [exe, "run", "CPU" if name[:3] == "CPU" else dev, dm, o]
                if name == "r14.2":
                    cmd[0] = old + "/fa_ref"; x["LD_LIBRARY_PATH"] = old + ":" + x.get("LD_LIBRARY_PATH", ""); x.pop(SW, None)
                rc, t = cap(cmd, "oper_%s.log" % key, x); arms.append(name + "=" + o)
                if rc or (hd > 256 and not dry and ("WMMA_512 launch" in t) != (name[0] not in "tCr")):
                    ST["void"].append("oper run %s D%d %s rc=%s" % (key, hd, name, rc))
            if not dry and open(arms[0][5:], "rb").read(1 << 24) == open(arms[1][5:], "rb").read(1 << 24):
                ST["void"].append("oper %s D%d %s: both arms gave the same bytes, one kernel ran twice" % (key, hd, kv))
            rc, t = cap([exe, "cmp", dm] + arms, "oper_%s.log" % key, env(d, "0", FA_STRIDE="64" if n > 1e5 else "4"), 7000); L = [x for x in t.splitlines() if x.startswith(("OP ", "RESULT "))]; g = collections.defaultdict(list)
            if rc or not L:
                ST["void"].append("oper cmp %s rc=%s %s" % (key, rc, t[-300:])); continue
            r = out["head %d kv %s, %d tokens" % (hd, kv, n)] = {"ops": sorted({x.split(" weight")[0].split(" ", 2)[2] for x in L if x.startswith("OP ")}), "median": {}}
            for x in L:
                if x.startswith("RESULT "):
                    q = [y.strip() for y in x[7:].split("|")]; g[int(q[0].split("/")[-1]), q[1]].append([float(y.split()[-1]) for y in q[2:]])
            for (nk, a_), v in sorted(g.items()):
                c = list(zip(*v)); r["median"]["n_kv %d | %s" % (nk, a_)] = "%d ops, gain %+.2e, signed %+.2e (largest %+.2e), toward zero %+.2e, rms %.2e, max %.2e, token-mean ratio %.1f, cos with emulation %.2f" % (
                    len(v), S.median(c[0]), S.median(c[1]), max(c[1], key=abs), S.median(c[2]), S.median(c[3]), max(c[4]), S.median(c[5]), S.median(c[6])); log("oper", key, "head %d kv %s" % (hd, kv), "n_kv %d | %s:" % (nk, a_), r["median"]["n_kv %d | %s" % (nk, a_)])
            if not dry:  # one query, the shape of a decode step: the kernel the backend itself picks
                e1 = env(d, "0", FA_NQ="1"); o1 = os.path.join(W, "o_q1.bin"); rc1, t1 = cap([exe, "run", dev, dm, o1], "oper_%s.log" % key, e1); rc2, t2 = cap([exe, "cmp", dm, "one query=" + o1], "oper_%s.log" % key, dict(e1, FA_NOEMU="1"), 5400); g1 = collections.defaultdict(list)
                for x in t2.splitlines():
                    if x.startswith("RESULT ") and "| one query |" in x:
                        q = [y.strip() for y in x[7:].split("|")]; g1[int(q[0].split("/")[-1])].append([float(y.split()[-1]) for y in q[2:]])
                if rc1 or rc2 or not g1:
                    ST["void"].append("oper one query %s D%d %s rc=%s %s" % (key, hd, kv, rc1, rc2))
                for nk, v in sorted(g1.items()):
                    c = list(zip(*v)); k1 = "n_kv %d | one query" % nk; r["median"][k1] = "%d ops, gain %+.2e, toward zero %+.2e, rms %.2e, max %.2e" % (len(v), S.median(c[0]), S.median(c[2]), S.median(c[3]), max(c[4])); log("oper", key, hd, kv, k1, r["median"][k1])
                os.path.exists(o1) and os.remove(o1)
            for f in [dm] + [x.split("=", 1)[1] for x in arms]:
                os.remove(f)
            log("oper", key, hd, kv, "%.0f s" % (time.time() - t0)); save()


TOPICS3 = ["the invention and spread of paper money", "how bees organise a hive", "the engineering of the Panama Canal", "why the sky is blue and sunsets are red", "the life and work of Johannes Kepler", "how bread rises", "the fall of Constantinople",
           "how the human eye forms an image", "the origins of jazz", "how bridges carry load", "the migration of arctic terns", "the history of public libraries"]
TOPICS2 = TOPICS + ["the discovery of penicillin and the start of the antibiotic age", "how the immune memory of plants differs from that of animals", "why the Hanseatic League rose and declined",
                    "how a refrigerator moves heat", "the history of the metric system", "how languages borrow words from each other", "the geology of volcanic islands", "how a sailing ship is steered"]


def chat_corpus(d, m, key, topics=None):
    """the scored model's own answers, each rendered with its chat template"""
    s = V.Server(d, m, ["-ngl", "99", "-c", "32768", "-np", "4", "-fa", "on", "--jinja"], {SW: "0"}, "OFF", "corpus2_" + key, 8); topics = topics or TOPICS2; end = "<turn|>\n" if key.startswith("g") else "<|im_end|>\n"; f = os.path.join(V.OUT, "chat_%s.txt" % key); U = "http://127.0.0.1:%d" % V.PORT
    try:
        assert s.wait(900), "server for the corpus"

        def ask(i):
            b = {"messages": [{"role": "user", "content": "Write a long, detailed essay of about 2000 words on %s." % topics[i]}], "chat_template_kwargs": {"enable_thinking": False}}
            pre = V.http(U + "/apply-template", b)["prompt"]; r = V.http(U + "/v1/chat/completions", dict(b, temperature=0.7, top_p=0.95, seed=2000 + i, max_tokens=3000))["choices"][0]["message"].get("content") or ""
            return (pre[5:] if pre.startswith("<bos>") else pre) + r + end
        with cf.ThreadPoolExecutor(4) as ex:
            t = "".join(ex.map(ask, range(len(topics))))
    finally:
        s.stop()
    open(f, "w", encoding="utf-8").write(t); log("chat corpus", key, len(t), "chars, starts", repr(t[:90])); return f


def kld2(W, bins, key, q4, q8, ctx=8192, chunks=4):
    import array, random
    d = bins["ship"]; b = bins[ST["best"]]; bf = os.path.join(W, "ref2.bin"); f = chat_corpus(d, q4, key); out = ST.setdefault("kld2", {}).setdefault(key, {})
    G, C = ["-ngl", "99"], ["-dev", "none", "-ngl", "0", "--no-op-offload", "-t", "16"]
    for rn, rm, rg in (("Q4 on the CPU", q4, C), ("Q8_0 tile", q8, G)):
        base = None
        for name, bd, on, ub, kv in (("REF", d, "0", 512, "f16"), ("tile", d, "0", 512, "f16"), ("tile again", d, "0", 512, "f16"), ("tile ub256", d, "0", 256, "f16"), ("tile ub128", d, "0", 128, "f16"), ("tile ub384", d, "0", 384, "f16"),
                                     ("wmma", b, "1", 512, "f16"), ("wmma ub256", b, "1", 256, "f16"), ("tile kv q8_0", d, "0", 512, "q8_0"), ("wmma kv q8_0", b, "1", 512, "q8_0")):
            ref = name == "REF"; dump = os.path.join(W, "dump.bin"); os.path.exists(dump) and os.remove(dump)
            c = [V.tool(bd, "llama-perplexity"), "-m", rm if ref else q4, "-fa", "on", "-f", f, "-c", str(ctx), "-b", "2048", "-ub", str(ub), "--chunks", str(chunks), "-ctk", kv, "-ctv", kv, "--kl-divergence-base", bf, "-lv", "4"] + (rg if ref else G)
            for _ in range(3):
                rc, t = cap(c + ([] if ref else ["--kl-divergence"]), "kld2_%s.log" % key, env(bd, on, PPL_SPECIAL="1", KLD_DUMP=dump), 5400)
                if rc or ref or re.search(r"Mean\s+KLD:", t):
                    break
            g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
            r = out["%s | %s" % (rn, name)] = {"rc": rc, "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "ln ppl ratio": g(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*(-?[\d.]+ ± +[\d.]+)"),
                                              "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+ ± +[\d.]+)"), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"), "max": g(r"Maximum KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "launches >=": max([int(x) for x in re.findall(r"WMMA_512 launch (\d+)", t)] or [0])}
            if not ref and os.path.exists(dump):
                v = array.array("f"); v.frombytes(open(dump, "rb").read())
                if name in ("tile", "tile kv q8_0"):
                    base = v
                else:  # paired with the tile arm of the same KV type, blocks of 64 tokens, 95% interval
                    df = [sum(v[i:i + 64]) / 64 - sum(base[i:i + 64]) / 64 for i in range(0, len(v) - 63, 64)]; rng = random.Random(1); bs = sorted(sum(rng.choices(df, k=len(df))) / len(df) for _ in range(2000))
                    r["KLD minus tile"] = "%+.6f [%+.6f, %+.6f]" % (sum(df) / len(df), bs[50], bs[1949])
            log("kld2", key, rn, name, json.dumps(r, ensure_ascii=False)); save()
            if rc or (not ref and r["mean"] is None):
                ST["void"].append("kld2 %s %s %s rc=%s" % (key, rn, name, rc))
                if ref:
                    break
        os.path.exists(bf) and os.remove(bf)


def kld385(W, bins, key, q4, plan=((8192, 4), (32768, 2)), dry=False):
    """what users feel of the fp16 value sum: KLD of each build against the same file on the CPU, by context length"""
    import array, random
    d = bins["ship"]; bf = os.path.join(W, "ref3.bin"); f = chat_corpus(d, q4, key, TOPICS2 + TOPICS3); out = ST.setdefault("kld2", {}).setdefault(key, {}); G, C = ["-ngl", "99"], ["-dev", "none", "-ngl", "0", "--no-op-offload", "-t", "16"]
    T, M = {SW: "0", "FA_TEST_TILE": "1"}, {SW: "1"}; ALL = [("REF", "ship", T, 512, "f16"), ("tile", "ship", T, 512, "f16"), ("tile fp32", "t32", T, 512, "f16"), ("tile ub256", "ship", T, 256, "f16"), ("tile ub128", "ship", T, 128, "f16"), ("tile fp32 ub256", "t32", T, 256, "f16"), ("wmma", "ship", M, 512, "f16"), ("wmma fp32", "f32", M, 512, "f16"), ("wmma ub256", "ship", M, 256, "f16"),
               ("wmma ub128", "ship", M, 128, "f16"), ("wmma fp32 ub256", "f32", M, 256, "f16"), ("tile kv q8_0", "ship", T, 512, "q8_0"), ("tile fp32 kv q8_0", "t32", T, 512, "q8_0"), ("wmma kv q8_0", "ship", M, 512, "q8_0"), ("wmma fp32 kv q8_0", "f32", M, 512, "q8_0")]
    for ctx, chunks in plan:
        V8 = {}
        for name, b, sw, ub, kv in ALL:
            ref = name == "REF"; dump = os.path.join(W, "dump.bin"); os.path.exists(dump) and os.remove(dump); d = bins.get(b, bins["ship"])
            c = [V.tool(d, "llama-perplexity"), "-m", q4, "-fa", "on", "-f", f, "-c", str(ctx), "-b", "2048", "-ub", str(ub), "--chunks", str(chunks), "-ctk", kv, "-ctv", kv, "--kl-divergence-base", bf, "-lv", "4"] + (C if ref else G); e = env(d, "0", PPL_SPECIAL="1", KLD_DUMP=dump, PPL_FIRST=str(max(ctx // 2, ctx - 8192))); e.update(sw); t0 = time.time()
            for _ in range(3):
                rc, t = cap(c + ([] if ref else ["--kl-divergence"]), "kld385_%s.log" % key, e, 9000)
                if rc or ref or re.search(r"Mean\s+KLD:", t):
                    break
            g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
            r = out["ctx %d | %s" % (ctx, name)] = {"rc": rc, "s": round(time.time() - t0), "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "ln ppl ratio": g(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*(-?[\d.]+ ± +[\d.]+)"),
                                                "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+ ± +[\d.]+)"), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"), "max": g(r"Maximum KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "launches >=": max([int(x) for x in re.findall(r"WMMA_512 launch (\d+)", t)] or [0])}
            if not ref and os.path.exists(dump):
                v = array.array("f"); v.frombytes(open(dump, "rb").read()); V8[name] = v; bn = name.replace(" fp32", "") if "fp32" in name else (name.split()[0] if "ub" in name else None)
                if bn in V8 and len(V8[bn]) == len(v):  # paired, blocks of 64 tokens, 95% interval: fp32 against its fp16 twin, a changed micro-batch against the default one
                    q = V8[bn]; df = [(sum(v[i:i + 64]) - sum(q[i:i + 64])) / 64 for i in range(0, len(v) - 63, 64)]; rng = random.Random(1); bs = sorted(sum(rng.choices(df, k=len(df))) / len(df) for _ in range(2000)); r["KLD minus '%s'" % bn] = "%+.6f [%+.6f, %+.6f]" % (sum(df) / len(df), bs[50], bs[1949])
            log("kld385", key, ctx, name, json.dumps(r, ensure_ascii=False)); save()
            if rc or (not ref and r["mean"] is None):
                ST["void"].append("kld385 %s %d %s rc=%s" % (key, ctx, name, rc))
                if ref:
                    break
        os.path.exists(bf) and os.remove(bf)


def text(bins, key, m):
    wiki, _ = V.prompts(); out = ST["text"].setdefault(key, {})
    for name, b, on, ub in (("tile", "ship", "0", 512), ("tile_aa", "ship", "0", 512), ("tile ub256", "ship", "0", 256), ("wmma", ST["best"], "1", 512)):
        s = V.Server(bins[b], m, ["-ngl", "99", "-c", "12288", "-np", "1", "-fa", "on", "--jinja", "-ub", str(ub)], {SW: on}, "OFF", "text_%s_%s" % (key, name.replace(" ", "_")), 8); r = []
        try:
            assert s.wait(900), "server"
            for i, n in enumerate((40, 1200, 6000, 30000)):
                q = "Summarise the main facts below in three paragraphs.\n\n" + wiki[50000 * i:50000 * i + n]
                r.append(V.http("http://127.0.0.1:%d/v1/chat/completions" % V.PORT, {"messages": [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False}})["choices"][0]["message"]["content"])
        except Exception as e:  # noqa: BLE001
            ST["void"].append("text %s %s %r" % (key, name, e))
        finally:
            s.stop()
        out[name] = r; ref = out["tile"]; pre = lambda a, c: next((i for i, (x, y) in enumerate(zip(a, c)) if x != y), min(len(a), len(c)))  # noqa: E731
        log("text", key, name, "chars equal to the tile arm:", ["%d/%d" % (pre(x, y), len(y)) for x, y in zip(r, ref)])
    save()


def bench(bins, key, m, rounds, t_end, kvs=("f16", "q8_0")):
    b = bins[ST["best"]]; arms = [("off", "0"), ("on", "1"), ("off_aa", "0")]
    for kv in kvs:
        got = ST["bench"].setdefault("%s kv %s" % (key, kv), {})
        for rd in range(rounds):
            if time.time() > t_end:
                ST["warn"].append("bench %s %s stopped after %d rounds" % (key, kv, rd)); break
            for i in range(3):
                name, on = arms[(i + rd) % 3]
                rc, t = cap([V.tool(b, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-ctk", kv, "-ctv", kv, "-p", "2048,8192,16384", "-n", "64", "-r", "2", "-o", "jsonl"], "bench_%s.log" % key, env(b, on))
                for ln in t.splitlines():
                    if ln.startswith("{"):
                        j = json.loads(ln); got.setdefault("pp%d" % j["n_prompt"] if j["n_prompt"] else "tg%d" % j["n_gen"], {}).setdefault(name, []).append(round(j["avg_ts"], 2))
                log("bench", key, kv, rd, name, rc, {k: v.get(name, [None])[-1] for k, v in got.items()}); save()


def summary():
    L = ["# Head 512 / 576 prompt attention on the WMMA kernel, gfx1151", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "row used: %s" % ST.get("best"), "", "## Op tests"] + ["- %s: %s" % x for x in ST["ops"].items()]
    L += ["", "## Op timing, 8192 cells x 512 queries (median us, speedup over the tile kernel)"] + ["- %s: %s" % (c, ", ".join("%s %.0f (%.2fx)" % (n, v[0], d["tile"][0] / v[0]) for n, v in d.items())) for c, d in ST["rows"].items() if "tile" in d]
    for k, d in ST["split"].items():
        L += ["", "## Kernel time of one prompt, %s" % k] + ["- %s: %s" % x for x in d.items()]
    for k, d in ST["kld"].items():
        L += ["", "## KLD against the Q8_0 model, %s" % k] + ["- %s: %s" % x for x in d.items()]
    for k, d in ST.get("oper", {}).items():
        L += ["", "## Op against fp64 on real tensors, %s" % k] + ["- %s, %s: %s" % (c, a, x) for c, r in d.items() for a, x in r["median"].items()] + ["- shapes %s: %s" % (c, r["ops"]) for c, r in d.items()]
    for k, d in ST.get("kld2", {}).items():
        L += ["", "## KLD on the model's own chat answers (against the CPU unless named), %s" % k] + ["- %s: %s" % x for x in d.items()]
    for k, d in ST["text"].items():
        L += ["", "## Greedy text, %s" % k] + ["- %s: equal to tile %d/%d" % (n, sum(a == b for a, b in zip(v, d["tile"])), len(d["tile"])) for n, v in d.items()]
    for k, d in ST["bench"].items():
        L += ["", "## llama-bench %s (median tok/s)" % k, "| test | off | on | off again | on vs off | off again vs off | rounds |", "|---|---|---|---|---|---|---|"]
        for t, a in d.items():
            if len(a) == 3:
                o, n, z = (S.median(a[x]) for x in ("off", "on", "off_aa")); L.append("| %s | %.1f | %.1f | %.1f | %+.2f%% | %+.2f%% | %s |" % (t, o, n, z, 100 * (n / o - 1), 100 * (z / o - 1), a))
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True); ST.pop("_rp", None); save()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--phases", required=True); ap.add_argument("--models", default="g26,g12"); ap.add_argument("--rows", default=",".join(ROWS)); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=120); ap.add_argument("--best", help="library of the op tests and of the bench"); ap.add_argument("--dry", help="folder of prebuilt binaries: harness check on this host"); ap.add_argument("--dry-gguf"); a = ap.parse_args()
    W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); t_end = time.time() + a.budget_min * 60; ph = a.phases.split(","); keys = a.models.split(","); paths, ready = {}, {k: threading.Event() for k in keys}

    def dl():
        for k in keys:
            repo, rev, fs = HF[k]
            for q, (f, sha, n) in fs.items():
                if q == "q8" and not {"kld", "kld2"} & set(ph):
                    continue
                dst = a.dry_gguf or os.path.join(W, "m", k, f)
                ok, msg = (True, "dry") if a.dry_gguf else V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), dst, sha, n); log("model", msg)
                if ok:
                    paths[k, q] = dst
            ready[k].set()
    threading.Thread(target=dl, daemon=True).start()
    try:
        bins = {"ship": a.dry} if a.dry else build(W, a.rows.split(","))
        if bins:
            if "ops" in ph:
                ops(bins[a.best or "ship"])
            rows(bins) if len(bins) > 1 or "rows" in ph else ST.update(best="ship"); a.best and ST.update(best=a.best); summary()
            for k in keys:
                ready[k].wait()
                if (k, "q4") not in paths:
                    ST["void"].append("download " + k); continue
                "split" in ph and split(W, bins, k, paths[k, "q4"])
                "text" in ph and text(bins, k, paths[k, "q4"])
                "kld" in ph and ((k, "q8") in paths and kld(W, bins, k, paths[k, "q4"], paths[k, "q8"]) or None)
                "oper" in ph and oper(W, bins, k, paths[k, "q4"])
                "kld2" in ph and ((k, "q8") in paths and kld2(W, bins, k, paths[k, "q4"], paths[k, "q8"], *((256, 2) if a.dry else ())) or None)
                "kld385" in ph and kld385(W, bins, k, paths[k, "q4"], *((((256, 2),), True) if a.dry else ()))
                "bench" in ph and bench(bins, k, paths[k, "q4"], a.rounds, t_end)
                summary(); a.dry_gguf or shutil.rmtree(os.path.join(W, "m", k), ignore_errors=True)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    summary(); return 0


if __name__ == "__main__":
    sys.exit(main())
