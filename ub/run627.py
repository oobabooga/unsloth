#!/usr/bin/env python3
"""Tile attention kernel that reads q4_0 / q8_0 K/V as stored (llama.cpp #31234, pin #627) on gfx1151: on (b13559 as it is) against off (test-only switch T627_OFF=1: K/V converted to fp16 or the vector / matrix kernel, as before that change). Same library, one switch.
Q8_0 KV: prompts of 2K / 8K / 16K, decode at depth 0 / 8K / 16K, 1 to 5 queries per call, MTP decode, error against fp64. b13559, commit checked."""
import argparse, collections, json, os, re, shutil, signal, statistics as S, subprocess, sys, threading, time, traceback, urllib.request
import vks as V
import fa
log = V.log; HERE = fa.HERE; SW = "T627_OFF"; ST = {"void": [], "warn": [], "bench": {}, "mtp": {}, "time": {}, "fp64": {}, "ops": {}, "calls": {}}; ARMS = [("off", "1"), ("on", None), ("off again", "1")]
MTP = ("mtp-gemma-4-12b-it.gguf", "145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b", 465109248); HEADS = {"q35": ((256, "2048,8192,16384", 16384),), "g12": ((512, "2048,8192,16384", 16384), (256, "1024,1536", 4096))}


def env(B, sw, **k):
    e = V.arm_env(B, "OFF", k); e.pop("GGML_VK_SITU", None); e.pop(SW, None)
    if sw:
        e[SW] = sw
    return e


def cap(c, lf, e, t=3600):
    r = subprocess.run([str(x) for x in c], capture_output=True, text=True, errors="replace", env=e, timeout=t)
    with open(os.path.join(V.OUT, lf), "a", encoding="utf-8") as f:
        f.write("$ %s=%s %s\n%s\n%s\n" % (SW, e.get(SW), " ".join(map(str, c)), r.stdout[-200000:], r.stderr[-20000:]))
    return r.returncode, r.stdout + r.stderr


def cnt(t):
    c = collections.Counter()
    for h, k, n in re.findall(r"T627_COUNT head (\d+) (\w+): (\d+)", t):
        c["head %s %s" % (h, k)] += int(n)
    return dict(c)


def engaged(n, c, where, need=True):
    q = sum(v for k, v in c.items() if k.endswith("q8_0"))
    if (n == "on" and need and not q) or (n != "on" and q):
        ST["void"].append("%s: arm %s, calls %s" % (where, n, c))


def build(W):
    Sd, Bd = os.path.join(W, "llama_src"), os.path.join(W, "build")
    for _ in range(3):
        if not subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", fa.TAG, "https://github.com/ggml-org/llama.cpp", Sd], timeout=1800).returncode:
            break
        shutil.rmtree(Sd, ignore_errors=True); time.sleep(20)
    head = subprocess.run(["git", "-C", Sd, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != fa.COMMIT:
        ST["void"].append("source %r" % head); return None
    edit(Sd); subprocess.run(["git", "-C", Sd, "diff"], stdout=open(os.path.join(V.OUT, "test.patch"), "w")); C = "/opt/rocm/lib/llvm/bin/clang"; t = time.time()
    fl = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF", "-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF",
          "-DCMAKE_PREFIX_PATH=/opt/rocm", "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++", "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    if V.run(["cmake", "-S", Sd, "-B", Bd] + fl, os.path.join(V.OUT, "cmake.log")) or V.run(["cmake", "--build", Bd, "--target", "llama-bench", "llama-server", "test-backend-ops", "-j", str(os.cpu_count() or 16)], os.path.join(V.OUT, "build.log")):
        ST["void"].append("build failed"); return None
    B = os.path.join(Bd, "bin"); log("built %.0f s" % (time.time() - t))
    if SW.encode() not in open(os.path.realpath(os.path.join(B, "libggml-hip.so")), "rb").read():
        ST["void"].append("switch missing in the library")
    if V.run([shutil.which("clang++") or C + "++", "-std=c++17", "-O3", "-march=haswell", "-w", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math", "-I" + Sd + "/include", "-I" + Sd + "/ggml/include", os.path.join(HERE, "fa_ref3.cpp"), "-L" + B, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-o", os.path.join(B, "fa_ref3")], os.path.join(V.OUT, "fa_ref_build.log")):
        ST["void"].append("fa_ref3 does not build"); return None
    return B


def edit(Sd):
    p = os.path.join(Sd, "ggml/src/ggml-cuda/fattn-tile.cu"); q = open(p).read(); a = "    const bool compiled = (GGML_CUDA_FA_Q4_0_Q4_0 && K->type == GGML_TYPE_Q4_0"; assert q.count(a) == 1
    q = q.replace(a, '    static const bool t_off = getenv("T627_OFF") != nullptr;\n    if (t_off) {\n        return false;\n    }\n' + a); open(p, "w").write("#include <cstdlib>\n" + q)
    p = os.path.join(Sd, "ggml/src/ggml-cuda/fattn-tile.cuh"); q = open(p).read(); a = "    constexpr size_t nbytes_shared = 0;\n"; assert q.count(a) == 1
    q = q.replace(a, a + '    static struct t627_cnt { long n = 0; ~t627_cnt() { if (n) { fprintf(stderr, "T627_COUNT head %d %s: %ld\\n", DKQ, ggml_type_name(type_K), n); } } } t_cnt; t_cnt.n++;\n'); open(p, "w").write("#include <cstdio>\n" + q)


def row(g):
    b = S.median(g["off"]); return {n: ["%.1f" % S.median(v), "%+.2f%%" % (100 * (S.median(v) / b - 1)), "%+.2f%%" % (100 * (S.median(x / y for x, y in zip(v, g["off"])) - 1)), [round(x, 2) for x in v]] for n, v in g.items()}


def save():
    L = ["# Quantized K/V read directly by the tile attention kernel, gfx1151, b13559, shared runner", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "op tests: %s" % ST["ops"], ""]
    for s, h in (("bench", "llama-bench, Q8_0 KV, tok/s"), ("mtp", "MTP decode, tok/s"), ("time", "Time per attention call, us (lower is better)")):
        L += ["## " + h, "", "| test | off | on | on against off, medians | on against off, median of rounds | off again against off |", "|---|---|---|---|---|---|"] + ["| %s | %s | %s | %s | %s | %s |" % (k, r["off"][0], r["on"][0], r["on"][1], r["on"][2], r["off again"][1]) for k, r in ST[s].items() if len(r) == 3] + [""]
    L += ["## Error against fp64, real tensors"] + ["- %s: %s" % x for x in ST["fp64"].items()] + ["", "## Tile kernel calls by K type"] + ["- %s: %s" % x for x in ST["calls"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1); return L


def bench(B, key, m, rounds):
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for rd in range(rounds):
        for i in range(3):
            n, sw = ARMS[(i + rd) % 3]
            for sh, want in ((["-p", "2048,8192,16384", "-n", "128", "-d", "0"], 4), (["-p", "0", "-n", "128", "-d", "8192,16384"], 2)):
                rc, t = cap([V.tool(B, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-ctk", "q8_0", "-ctv", "q8_0", "-r", "1", "-o", "jsonl"] + sh, "bench.log", env(B, sw)); R = [json.loads(x) for x in t.splitlines() if x.startswith("{")]; c = cnt(t); ST["calls"]["%s bench %s, %s" % (key, "prompts" if want == 4 else "decode at depth", n)] = c; engaged(n, c, "bench " + key)
                if rc or len(R) != want:
                    ST["void"].append("bench %s %s rc %s rows %d" % (key, n, rc, len(R)))
                for j in R:
                    g["%s, %s" % (key, "prompt %d" % j["n_prompt"] if j["n_prompt"] else "decode after %d" % j["n_depth"])][n].append(j["avg_ts"])
        ST["bench"].update({k: row(v) for k, v in g.items() if len(v) == 3}); save(); log("bench", key, rd, {k: ST["bench"][k]["on"][:2] for k in g if k in ST["bench"]})


def ops(W, B, key, m, tx, rounds):
    for H, pts, ctx in HEADS[key]:
        d = os.path.join(W, "ops.bin"); X = os.path.join(B, "fa_ref3"); rc, t = cap([X, "dump", m, tx, "q8_0", d, str(ctx), str(H), pts], "real.log", env(B, None)); g = collections.defaultdict(lambda: collections.defaultdict(list))
        if rc:
            ST["void"].append("dump %s %d %s" % (key, H, t[-300:])); continue
        for rd in range(rounds):
            for nq in "12345":
                for i in range(3):
                    n, sw = ARMS[(i + rd) % 3]; rc, t = cap([X, "time", "ROCm0", d, "300"], "time.log", env(B, sw, FA_NQ=nq)); r = re.findall(r"TIME n_kv (\d+) .*?median ([\d.]+) us", t); c = cnt(t); ST["calls"]["%s head %d, %s queries, %s" % (key, H, nq, n)] = c; engaged(n, c, "time %s %d nq %s" % (key, H, nq), False)
                    if rc or not r:
                        ST["void"].append("time %s %d %s rc %s" % (key, H, n, rc)); return
                    for k, us in r:
                        g["%s, head %d, %s queries, %5d cells" % (key, H, nq, int(k))][n].append(float(us))
        ST["time"].update({k: row(v) for k, v in sorted(g.items())}); save()
        for nq in ("1", "2", "4"):
            L = []
            for n, sw in ARMS[:2]:
                o = os.path.join(W, "o_%s.bin" % n); cap([X, "run", "ROCm0", d, o], "real.log", env(B, sw, FA_NQ=nq)); L.append("%s=%s" % (n, o))
            rc, t = cap([X, "cmp", d] + L, "real.log", env(B, None, FA_NQ=nq, FA_NOEMU="1", FA_STRIDE="1")); q = collections.defaultdict(list)
            for y in t.splitlines():
                if y.startswith("RESULT "):
                    z = [a.strip() for a in y[7:].split("|")]; q[int(z[0].split("/")[-1]), z[1]].append([float(a.split()[-1]) for a in z[2:]])
            for (nk, a), v in sorted(q.items()):
                c = list(zip(*v)); ST["fp64"]["%s, head %d, %d cells, %s queries | %s" % (key, H, nk, nq, a)] = "rms %.4f%%, worst %.3f%%" % (100 * S.median(c[3]), 100 * max(c[3]))
        os.remove(d); save()


def mtp(B, m, md, tx, rounds, port=8127):
    g = collections.defaultdict(lambda: collections.defaultdict(list)); text = open(tx, encoding="utf-8").read(); ask = "<|turn>user\nWrite a detailed essay of 600 words on what the texts above have in common.<turn|>\n<|turn>model\n"
    for rd in range(rounds):
        for i in range(3):
            n, sw = ARMS[(i + rd) % 3]; lf = open(os.path.join(V.OUT, "server_%s_%d.log" % (n.replace(" ", "_"), rd)), "w")
            p = subprocess.Popen([os.path.join(B, "llama-server"), "-m", m, "-md", md, "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "-ngl", "99", "-ngld", "99", "-fa", "on", "-c", "24576", "-np", "1", "-b", "2048", "-ub", "512", "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1", "--port", str(port), "--no-webui"], stdout=lf, stderr=subprocess.STDOUT, env=env(B, sw))
            try:
                for _ in range(240):
                    time.sleep(1)
                    try:
                        if json.loads(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3).read()).get("status") == "ok":
                            break
                    except Exception:  # noqa: BLE001
                        if p.poll() is not None:
                            raise RuntimeError("server ended %s" % p.returncode)
                for chars in (8000, 64000):
                    q = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=json.dumps({"prompt": text[:chars] + ask, "n_predict": 256, "temperature": 0, "ignore_eos": True, "cache_prompt": False}).encode(), headers={"Content-Type": "application/json"}); r = json.loads(urllib.request.urlopen(q, timeout=900).read())["timings"]
                    g["g12 with MTP, after %d tokens" % r["prompt_n"]][n].append(r["predicted_per_second"]); g["g12 with MTP, prompt of %d tokens" % r["prompt_n"]][n].append(r["prompt_per_second"]); ST["calls"]["mtp drafts, %d tokens, %s" % (r["prompt_n"], n)] = {"drafted": r.get("draft_n"), "accepted": r.get("draft_n_accepted")}
                    if not r.get("draft_n"):
                        ST["void"].append("mtp %s: nothing drafted" % n)
            except Exception as e:  # noqa: BLE001
                ST["void"].append("mtp %s round %d: %r" % (n, rd, e))
            p.send_signal(signal.SIGINT)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
            lf.close(); c = cnt(open(lf.name, errors="replace").read()); ST["calls"]["mtp server, " + n] = c; engaged(n, c, "mtp")
        ST["mtp"].update({k: row(v) for k, v in g.items() if len(v) == 3}); save(); log("mtp", rd, {k: v["on"][:2] for k, v in ST["mtp"].items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=6); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); M, R = {}, []
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); tx = {}
    for k, (u, e, z) in {"q35": ("<|im_start|>user\n", "<|im_end|>\n", "<|im_start|>assistant\n"), "g12": ("<|turn>user\n", "<turn|>\n", "<|turn>model\n")}.items():
        tx[k] = os.path.join(W, k + ".txt"); open(tx[k], "w", encoding="utf-8").write("".join("%sSummarise this text in three paragraphs.\n\n%s%s%s%s%s" % (u, wiki[9000*i:9000*i+5000], e, z, wiki[9000*i+5000:9000*i+9000], e) for i in range(60)))

    def dl():
        for k in ("q35", "g12"):
            repo, rev, fs = fa.HF[k]; f, sha, n = fs["q4"]; M[k] = os.path.join(W, "m", f); R.append(V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), M[k], sha, n))
        repo, rev, _ = fa.HF["g12"]; M["mtp"] = os.path.join(W, "m", MTP[0]); R.append(V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, MTP[0]), M["mtp"], MTP[1], MTP[2]))
    th = threading.Thread(target=dl); th.start()
    try:
        B = build(W); th.join(); log("models", R)
        if len(R) != 3 or not all(x[0] for x in R):
            ST["void"].append("download %s" % R)
        elif B:
            for n, sw in ARMS[:2]:
                rc, t = cap([V.tool(B, "test-backend-ops"), "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT", "-p", "type_(K|KV)=(q4_0|q8_0)"], "ops.log", env(B, sw)); ST["ops"][n] = [rc, (re.findall(r"\d+/\d+ tests passed", t) or [None])[-1]]
                if rc:
                    ST["void"].append("op tests %s rc %s" % (n, rc))
            for k in ("q35", "g12"):
                bench(B, k, M[k], a.rounds)
            mtp(B, M["g12"], M["mtp"], tx["g12"], a.rounds)
            for k in ("q35", "g12"):
                ops(W, B, k, M[k], tx[k], 3)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(save()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
