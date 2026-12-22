#!/usr/bin/env python3
"""q371.py: rows 371 (LLAMA_QSA_POOL_INPLACE) and 372 (GGML_HIP_MMQ_F16_WMMA) on a real GPU, Studio's own argv, Qwen4 UD-Q4_K_XL.
--mode func: op tests, tiny-model logit hashes, a same-text suite (MTP, image, rollback, save / restore), KLD against BF16 logits.
--mode time: rotated arms, fresh server per launch. bins A = published b13171-mix-036ab38, B = with both changes."""
import argparse, base64, hashlib, json, lzma, os, re, shutil, statistics as S, struct, subprocess, sys, threading, time, traceback, zlib
import vks as V, lay as Y
HERE = os.path.dirname(os.path.abspath(__file__)); log = V.log
REPO, REV = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
Q4 = Y.HF["qwen4"][2] + [("mmproj-F16.gguf", "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6", 899283200)]
BF = [("BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf", "395c2816afa6350a6ad980d892c562912962d59c3057bde68c186536ead23bf1", 36113704416),
      ("BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf", "abb6e4ca93dbed61788cddb2d27e2c9d1f8b75997a86637c54a234b05d79bbb4", 35736365888),
      ("BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf", "44bd68cdb9d018921156a0f8616163ca89876c37f61152f8ecb88f6496d11dc9", 40960917696)]
QI, WM = "LLAMA_QSA_POOL_INPLACE", "GGML_HIP_MMQ_F16_WMMA"
W = lambda n: {WM: str(n)}  # noqa: E731
NP = 4  # server slots, read from the argv
Q = {QI: "1"}; C = {"LLAMA_QSA_COMPACT_INDEXER": "1"}
ARMS = {"func": [("BASE", "A", {}), ("OFF", "B", {}), ("QI", "B", Q), ("OFF_aa", "B", {}), ("QI_aa", "B", Q)],
        "time": {"hip": [("OFF", "B", {}), ("W1", "B", W(1)), ("W2", "B", W(2)), ("W3", "B", W(3)), ("QI", "B", Q), ("OFF_aa", "B", {})],
                 "vk": [("OFF", "B", {}), ("QI", "B", Q), ("OFF_aa", "B", {})], "metal": [("OFF", "B", {}), ("QI", "B", Q), ("OFF_aa", "B", {})], "cuda": [("OFF", "B", {}), ("QI", "B", Q), ("CTX", "B", {}), ("OFF_aa", "B", {})]}}
PAT = {"free_mib": r"(?i)moe.cache[^\n]*\d+ slots", "engaged": r"one key per cell \(LLAMA_QSA_POOL_INPLACE=1\)", "regrouped": r"was regrouped", "w_dense": r"fp16 WMMA for the dense", "w_routed": r"fp16 WMMA for the routed",
       "lend_growths": r"KV lend: growth [0-9]", "errors": r"(?i)GGML_ASSERT|failed to decode|nan"}


def png(w, h, k):  # a synthetic picture: gradient, a filled square, stripes
    rows = bytearray()
    for y in range(h):
        rows.append(0)
        for x in range(w):
            r, g, b = (x * 255 // w, y * 255 // h, 80 + 40 * k)
            if w // 5 < x < w // 2 and h // 4 < y < h * 3 // 4: r, g, b = 220, 30, 30
            elif x > w * 3 // 4 and (y // (h // 12)) % 2: r, g, b = 20, 60, 230
            rows += bytes((r, g, b))
    c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))  # noqa: E731
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(bytes(rows), 6)) + c(b"IEND", b"")).decode()


def md(x):
    return hashlib.md5((x if isinstance(x, str) else json.dumps(x, sort_keys=True)).encode()).hexdigest()[:12]


def post(path, body, timeout=1800):
    return V.http("http://127.0.0.1:%d%s" % (V.PORT, path), body, timeout)


def suite(s, row):
    """Every item: text and top-5 log probabilities. Same requests, same order, one server per arm."""
    wiki, idp = V.prompts(); R = row["items"] = {}; K = 0 if NP == 1 else 1

    def rec(name, r, chat=False):
        if chat:
            m = r["choices"][0]["message"]; t = (m.get("reasoning_content") or "") + "\n##\n" + (m.get("content") or ""); lp = r["choices"][0].get("logprobs")
        else:
            t = r["content"]; lp = r.get("completion_probabilities")
        tm = r.get("timings", {})
        R[name] = {"text": md(t), "lp": md(lp) if lp else None, "head": t[:160], "cached": tm.get("cache_n"), "prompt_n": tm.get("prompt_n"), "draft": [tm.get("draft_n"), tm.get("draft_n_accepted")]}
        return t

    def chat(name, msgs, n=160, **kw):
        return rec(name, post("/v1/chat/completions", {"messages": msgs, "max_tokens": n, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": True, **kw}), True)
    for k, p in idp.items():
        rec(k, s.complete(p, 128)); rec(k + "_lp", s.complete(p, 48, n_probs=5))
    p12 = V.tok_slice(s, wiki[40000:], 12000)
    rec("long12k", s.complete(p12 + "\n\nIn short, the text says", 128, cache_prompt=True, id_slot=0))
    rec("long12k_lp", s.complete(p12 + "\n\nIn short, the text says", 48, cache_prompt=True, id_slot=0, n_probs=5))
    toks = post("/tokenize", {"content": p12})["tokens"]
    for i, cut in enumerate((11000, 10001, 9002, 8003, 7999)):  # each phase of a block of 4
        rec("rollback%d" % i, s.complete(toks[:cut] + post("/tokenize", {"content": "\n\nSummary number %d:" % i})["tokens"], 64, cache_prompt=True, id_slot=0, n_probs=5))
    a = rec("save_a", s.complete(p12 + "\n\nThree facts:", 64, cache_prompt=True, id_slot=K))
    row["save"] = post("/slots/%d?action=save" % K, {"filename": "s1.bin"}); post("/slots/%d?action=erase" % K, {})
    row["restore"] = post("/slots/%d?action=restore" % K, {"filename": "s1.bin"})
    rec("restored", s.complete(p12 + "\n\nThree facts:" + a + "\n\nAnd a fourth:", 64, cache_prompt=True, id_slot=K, n_probs=5))
    for i, (w, h) in enumerate(() if os.environ.get("DRY_GGUF") else ((512, 384), (1600, 1200))):
        m = [{"role": "user", "content": [{"type": "text", "text": wiki[1000:1000 + 3000 * i + 7]}, {"type": "image_url", "image_url": {"url": png(w, h, i)}},
                                         {"type": "text", "text": "Describe the shapes and colours in this picture."}]}]
        t = chat("image%d" % i, m, logprobs=True, top_logprobs=5)
        m += [{"role": "assistant", "content": t.split("\n##\n")[-1] or "A red square."}, {"role": "user", "content": "Which colour has the square? One word, then explain."}]
        chat("image%d_turn2" % i, m); chat("image%d_edit" % i, m[:-1] + [{"role": "user", "content": "How many stripes are there?"}])
    m = [{"role": "user", "content": "Write a Python function that merges two sorted lists, then test it."}]
    t = chat("chat1", m, 400); m += [{"role": "assistant", "content": t.split("\n##\n")[-1] or "ok"}, {"role": "user", "content": "Now make it a generator."}]
    chat("chat2", m, 300); chat("sampled", m[:1], 200, temperature=0.7, top_k=20, top_p=0.95, seed=7)
    out = {}
    th = [threading.Thread(target=lambda i=i: out.update({i: s.complete(wiki[60000 + 5000 * i:60000 + 5000 * i + 9000] + "\n\nThe text is about", 96)["content"]})) for i in range(4)]
    [x.start() for x in th]; [x.join() for x in th]
    row["par4"] = {i: out.get(i, "MISSING")[:120] for i in range(4)}; row["par4_md5"] = {i: md(out.get(i, "")) for i in range(4)}


def timing(s, row, rd):
    wiki, idp = V.prompts()
    p8 = V.tok_slice(s, wiki[30000 + 9000 * rd:], 8192); row["pp8k"] = [s.complete(p8, 1)["timings"]["prompt_per_second"] for _ in range(5)][1:]
    p32 = V.tok_slice(s, wiki[100000 + 50000 * rd:], 32768); row["pp32k"] = [s.complete(p32, 1)["timings"]["prompt_per_second"] for _ in range(2)]
    f = lambda r: (r["timings"]["predicted_per_second"], md(r.get("content") or r["choices"][0]["message"]), [r["timings"].get("draft_n"), r["timings"].get("draft_n_accepted")])  # noqa: E731
    p16 = V.tok_slice(s, wiki[400000 + 70000 * rd:], 16384) + "\n\nContinue the text above:"
    for k, n in (("d0", 2), ("d16k", 2), ("chat", 2)):
        rs = []
        for i in range(n):
            if k == "d0": r = s.complete(["Write a long, detailed story about a lighthouse keeper and the sea.", "Explain step by step how a compiler works."][i], 384, ignore_eos=True)
            elif k == "d16k": r = s.complete(p16, 256, ignore_eos=True, cache_prompt=i > 0)
            else: r = post("/v1/chat/completions", {"messages": [{"role": "user", "content": ["Write a Python class for an LRU cache with tests.", "Compare three ways to heat a house."][i]}], "max_tokens": 384, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False})
            rs.append(f(r))
        row[k] = [x[0] for x in rs]; row[k + "_text"] = [x[1] for x in rs]; row[k + "_draft"] = [x[2] for x in rs]


def vram():
    try: return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout.split()[0])
    except Exception: return None  # noqa: BLE001


def fill(s, row):  # one prompt that fills the planned context almost to the end, then an answer: does the plan really fit?
    wiki, _ = V.prompts(); n = int(s.cmd[s.cmd.index("-c") + 1]) - 1024; p = V.tok_slice(s, wiki, n); r = s.complete(p, 128, ignore_eos=True); t = r["timings"]
    row["fill"] = {"tokens": t["prompt_n"], "pp": t["prompt_per_second"], "decode": t["predicted_per_second"], "n": t["predicted_n"], "vram_full": vram(), "text": r["content"][:200]}
    row["after"] = s.complete("The capital of France is", 16)["content"]


def launch(bins, arm, mpath, tail, senv, tag, threads, fn, st, bucket):
    global NP; NP = int(tail[tail.index("--parallel") + 1]) if "--parallel" in tail else 4
    name, b, env = arm; row = {"arm": name, "tag": tag, "host": Y.host()}
    s = Y.Srv(bins[b], mpath, tail, {**senv, **env}, tag, threads)
    try:
        if not s.wait(1500): row["error"] = "not healthy rc=%s" % s.p.poll()
        else: row["load_s"] = s.load_s; s.complete("Hello", 8); row["vram"] = vram(); fn(s, row); row["vram_end"] = vram()
    except Exception as e:  # noqa: BLE001
        row["error"] = "%s: %s" % (type(e).__name__, e); traceback.print_exc()
        if hasattr(e, "read"): row["error"] += e.read()[:300].decode("utf-8", "replace")
    finally:
        s.stop(); t = open(s.lf, encoding="utf-8", errors="replace").read()
        row["log"] = {k: len(re.findall(p, t)) for k, p in PAT.items()}
        row["kv"] = re.findall(r"(?:llama_kv_cache|indexer)[^\n]*size = *[\d.]+ MiB[^\n]*", t)[:8]; row["indexer"] = (re.findall(r"creating indexer KV cache.*?(?<!buffer )size = *([\d.]+) MiB", t, re.S) or [None])[:2]; row["moe"] = [x[-220:] for x in re.findall(r"[^\n]*(?i:moe.cache)[^\n]*(?:slots|MiB)[^\n]*", t)[:4]]; row["asserts"] = re.findall(r"[^\n]*(?:GGML_ASSERT|failed to)[^\n]*", t)[:3]
        st.setdefault(bucket, []).append(row); log("launch", tag, json.dumps({k: v for k, v in row.items() if k != "items"})[:900]); Y.save(st)


def tiny(bins, st, be):
    tg = os.path.join(st["_W"], "tiny.gguf"); z = os.path.join(HERE, "tiny.gguf.xz"); open(tg, "wb").write(lzma.open(z).read()) if os.path.exists(z) else __import__("tinygen").make(tg); r = st["tiny"] = {}
    for ngl in ("0", "99"):
        for cfg in ("1 f16 1", "1 q8_0 1", "0 f16 1", "1 f16 0"):
            for name, b, env in (("BASE", "A", {}), ("OFF", "B", {}), ("QI", "B", Q), ("QI_compact", "B", {**Q, **C}), ("compact_A", "A", C), ("compact_B", "B", C), ("BASE_aa", "A", {})):
                p = subprocess.run([V.tool(bins[b], "test-qsa-pool-inplace"), tg] + cfg.split(), capture_output=True, text=True, errors="replace", env=V.arm_env(bins[b], "OFF", {**env, "NGL": ngl}), timeout=600)
                t = p.stdout + p.stderr; h = re.findall(r"hash=(\w+)", t); r["ngl%s|%s|%s" % (ngl, cfg, name)] = {"rc": p.returncode, "hash": h[-1] if h else None, "engaged": len(re.findall(PAT["engaged"], t)), "regrouped": len(re.findall("was regrouped", t))}
                if p.returncode or not h: log("tiny FAIL", ngl, cfg, name, t[-1500:])
            q = {n: r["ngl%s|%s|%s" % (ngl, cfg, n)]["hash"] for n in ("BASE", "OFF", "QI", "QI_compact", "BASE_aa")}
            log("tiny ngl", ngl, cfg, "SAME" if len(set(q.values())) == 1 and q["BASE"] else "DIFF", q)


def ops(bins, st):
    for op in ("MUL_MAT_ID", "MUL_MAT"):
        for n in ((1, 0) if st["mode"] == "time" else (1, 0, 2, 3)):
            lf = "ops_%s_%d.log" % (op, n)
            rc = Y.sh([V.tool(bins["B"], "test-backend-ops"), "test", "-b", "ROCm0", "-o", op], lf, env=V.arm_env(bins["B"], "OFF", W(n)), timeout=2400)
            t = re.sub(r"\x1b\[[0-9;]*m", "", open(os.path.join(V.OUT, lf), encoding="utf-8", errors="replace").read())
            st["ops"]["%s W%d" % (op, n)] = o = {"rc": rc, "passed": re.findall(r"(\d+/\d+) tests passed", t), "fail": [x.strip()[:220] for x in t.splitlines() if "FAIL" in x][:12], "n_fail": sum(": FAIL" in x or x.endswith("FAIL") for x in t.splitlines()),
                                                 "dense": len(re.findall(PAT["w_dense"], t)), "routed": len(re.findall(PAT["w_routed"], t))}
            log("ops", op, n, json.dumps(o)); Y.save(st)
    st["stop372"] = bad = [k for k, o in st["ops"].items() if o["n_fail"] or o["rc"] or not o["passed"]]; log("fp16 WMMA:", "STOPPED %s" % bad if bad else "op tests pass")


def kld(bins, st, be, q4, bf16, dev):
    for shape, c, ch in (("2k", 2048, 24), ("16k", 16384, 3)):
        out = st["kld"][shape] = {}; f = os.path.join(st["_W"], "ref_%s.bin" % shape)
        runs = [("REF_BF16", "B", {}, bf16, 1024), ("OFF", "B", {}, q4, 1024), ("QI", "B", Q, q4, 1024)] + ([("W1", "B", W(1), q4, 1024), ("W2", "B", W(2), q4, 1024), ("W3", "B", W(3), q4, 1024)] if be == "hip" and not st.get("stop372") else []) + [("OFF_ub512", "B", {}, q4, 512), ("OFF_aa", "B", {}, q4, 1024)]
        for i, (name, b, env, m, ub) in enumerate(runs):
            lf = "kld_%s_%s.log" % (shape, name)
            cmd = [V.tool(bins[b], "llama-perplexity"), "-m", m, "-ngl", "99", "-fa", "on", "-dev", dev, "-f", os.path.join(HERE, "wiki.test.raw"), "-c", str(c), "-b", "2048", "-ub", str(ub), "--chunks", str(ch), "--verbosity", "4", "--kl-divergence-base", f] + (["--kl-divergence"] if i else [])
            rc = Y.sh(cmd, lf, env=V.arm_env(bins[b], "OFF", env), timeout=3000)
            t = open(os.path.join(V.OUT, lf), encoding="utf-8", errors="replace").read(); g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
            out[name] = {"rc": rc, "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+[^\n]*)"), "median": g(r"Median\s+KLD:\s*(-?[\d.]+)"), "p99": g(r"99.0%\s+KLD:\s*([\d.]+)"),
                         "max": g(r"Maximum KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+[^\n]*)"), "log": {k: len(re.findall(p, t)) for k, p in PAT.items() if k != "errors" and re.search(p, t)}}
            log("kld", shape, name, json.dumps(out[name])); Y.save(st)
            if rc and not i: st["warn"].append("BF16 reference rc=%d: %s" % (rc, t[-400:])); break
        if os.path.exists(f): os.remove(f)


def summarize(st, a, arms):
    o = ["# q371 %s %s %s" % (a.mode, a.be, st.get("devices")), "void: %s" % st["void"], "warn: %s" % st["warn"], "studio %s" % st.get("studio_commit"), "argv: %s" % json.dumps(st["argv"])[:1500], "fp16 WMMA stopped by op tests: %s" % st.get("stop372")]
    o += ["ops %s: %s" % kv for kv in st["ops"].items()] + ["tiny %s: %s" % kv for kv in st.get("tiny", {}).items()]
    fr = {r["arm"]: r for r in st.get("func", [])}
    for n, r in fr.items():
        b = fr.get("BASE", {}).get("items", {}); it = r.get("items", {})
        d = [k for k in b if it.get(k, {}).get("text") != b[k]["text"] or it.get(k, {}).get("lp") != b[k]["lp"]]
        o.append("func %s: %d/%d items identical to BASE, differ %s, error %s, log %s, kv %s, parallel same %s" % (n, len(b) - len(d), len(b), d, r.get("error"), r["log"], [r["indexer"]] + r["kv"][:4], bool(r.get("par4_md5")) and r.get("par4_md5") == fr.get("BASE", {}).get("par4_md5")))
    o += ["%s: %s" % (r["arm"], json.dumps({k: r.get(k) for k in ("error", "fill", "after", "vram", "indexer", "log")})) for r in st.get("fill", [])] + (["planned context main / patched: %s" % st["ctx"]] if st.get("ctx") else [])
    rs = [r for r in st.get("time", []) if "error" not in r]; cells = ("pp8k", "pp32k", "d0", "d16k", "chat")
    if rs:
        med = {(n, c): [S.median(r[c]) for r in rs if r["arm"] == n] for n, _, _ in arms for c in cells}
        o += ["", "| arm | " + " | ".join(cells) + " | text = OFF |", "|" + "---|" * (len(cells) + 2)]
        tx = {(r["round"], k): r[k + "_text"] for r in rs if r["arm"] == "OFF" for k in ("d0", "d16k", "chat")}
        for n, _, _ in arms:
            v = []
            for c in cells:
                off = {r["round"]: S.median(r[c]) for r in rs if r["arm"] in ("OFF",)}; aa = {r["round"]: S.median(r[c]) for r in rs if r["arm"] == "OFF_aa"}
                x = [S.median(r[c]) / S.mean([z[r["round"]] for z in (off, aa) if r["round"] in z]) - 1 for r in rs if r["arm"] == n and r["round"] in off]
                v.append("%.1f (%+.2f%%; %s)" % (S.median(med[n, c]), 100 * S.median(x), " ".join("%+.1f" % (100 * y) for y in x)) if med[n, c] and x else "-")
            same = [r[k + "_text"] == tx.get((r["round"], k)) for r in rs if r["arm"] == n for k in ("d0", "d16k", "chat")]
            o.append("| %s | %s | %d/%d |" % (n, " | ".join(v), sum(same), len(same)))
        o += ["logs: %s" % {r["tag"]: r["log"] for r in rs}, "indexer MiB: %s" % {r["arm"]: r["indexer"] for r in rs}, "vram MiB after load / end: %s" % {r["tag"]: [r.get("vram"), r.get("vram_end")] for r in rs}, "moe cache: %s" % json.dumps({r["arm"]: r.get("moe") for r in rs}, indent=0), "drafts: %s" % {r["tag"]: r.get("d0_draft") for r in rs}, "errors: %s" % [(r["tag"], r["error"]) for r in st["time"] if "error" in r]]
    o += ["kld %s %s: %s" % (s, k, v) for s, d in st["kld"].items() for k, v in d.items()]
    t = "\n".join(map(str, o)) + "\n"; open(os.path.join(V.OUT, "SUMMARY_%s.md" % a.be), "w").write(t); print(t, flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--work", required=True); p.add_argument("--be", required=True); p.add_argument("--mode", required=True); p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--budget-min", type=float, default=130); p.add_argument("--threads", type=int, default=8); p.add_argument("--dry-bins"); p.add_argument("--no-bf16", action="store_true"); p.add_argument("--no-ops", action="store_true"); p.add_argument("--mpath", help="first shard already on this machine (its mmproj-F16.gguf beside it): no download"); p.add_argument("--ctx-ratio", type=float, default=0); p.add_argument("--model", default="q4"); 
    a = p.parse_args(); WD = os.path.abspath(a.work); V.OUT = os.path.join(WD, "out_%s_%s%s" % (a.be, a.mode, "" if a.model == "q4" else "_" + a.model)); FS = Q4
    for x in (V.OUT, WD + "/dl", WD + "/m", WD + "/bins", WD + "/build"): os.makedirs(x, exist_ok=True)
    st = {"void": [], "warn": [], "argv": {}, "ops": {}, "kld": {}, "_W": WD, "mode": a.mode, "be": a.be}; end = time.time() + a.budget_min * 60
    arms = ARMS["func"] if a.mode == "func" else ARMS["time"][a.be]
    if a.dry_bins:  # local check of this script only: tiny model, CPU, no image
        A, B = a.dry_bins.split(","); bins = {"A": A, "B": B}; m = os.environ.get("DRY_GGUF") or os.path.join(WD, "tiny.gguf"); os.environ.get("DRY_GGUF") or tiny(bins, st, a.be); tail = ["--parallel", "4", "--kv-unified", "-c", "262144", "--override-kv", "qwen4exp.context_length=int:262144", "-ngl", "0", "--flash-attn", "on", "--jinja", "--slot-save-path", WD]
        for rd in range(a.rounds if a.mode == "time" else 1):
            for x in arms: launch(bins, x, m, tail, {}, "%s_r%d" % (x[0], rd), 4, suite if a.mode == "func" else lambda s, r, rd=rd: (r.update(round=rd), timing(s, r, rd)), st, a.mode)
        Y.save(st); summarize(st, a, arms); return 0
    ok = {}; mdir = os.path.join(WD, "m", "qwen4" if a.model == "q4" else a.model); bdir = os.path.join(WD, "m", "bf16")

    if a.mpath: mdir = os.path.dirname(a.mpath); ok[mdir] = True

    def dl():
        if a.mpath: return
        for d, fs in [(mdir, FS)] + ([(bdir, BF)] if a.mode == "func" and a.be not in ("cuda", "metal") and not a.no_bf16 else []):
            r = [V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (REPO, REV, f), os.path.join(d, os.path.basename(f)), sha, n) for f, sha, n in fs]; log("models", r); ok[d] = all(x[0] for x in r)
    th = threading.Thread(target=dl, daemon=True); th.start(); cap = {}
    vp = os.path.join(WD, "venv_cap", "bin", "python"); tc = threading.Thread(target=lambda: cap.update(r=(sys.executable, V.pip(sys.executable, ["-q"] + V.CAP_DEPS, "capdeps")) if a.be == "cuda" else (vp, "-") if os.path.exists(vp) else V.capture_python(WD)), daemon=True); tc.start()
    V.TARGETS[:] = ["llama-server", "llama-perplexity", "test-backend-ops", "test-qsa-pool-inplace"]
    BW = os.path.join(WD, a.be); [os.makedirs(os.path.join(BW, x), exist_ok=True) for x in ("bins", "build", "dl")]
    done = os.path.join(BW, "bins", "ok"); bins = {x: os.path.join(BW, "bins", x) for x in "AB"} if os.path.exists(done) else Y.build(BW, a.be, st)
    if bins is None: Y.save(st); summarize(st, a, arms); return 3
    open(done, "w").close()
    r = subprocess.run([V.tool(bins["B"], "llama-server"), "--list-devices"], capture_output=True, text=True, env=V.arm_env(bins["B"], "OFF"), errors="replace"); dev = {"vk": "Vulkan0", "hip": "ROCm0", "cuda": "CUDA0", "metal": "MTL0"}[a.be]
    st["devices"] = [x.strip() for x in (r.stdout + r.stderr).splitlines() if re.search(r"(Vulkan|ROCm|CUDA|MTL)\d", x)]; log(st["devices"])
    if not any(d.startswith(dev) for d in st["devices"]) or any("llvmpipe" in d for d in st["devices"][:1]): st["void"].append("no GPU: %s" % st["devices"]); Y.save(st); summarize(st, a, arms); return 3
    if a.be == "hip" and not a.no_ops:
        ops(bins, st); Y.save(st)
        if st["stop372"]: arms = [x for x in arms if x[0][0] != "W"]
    if a.mode == "func":
        tiny(bins, st, a.be); Y.save(st); summarize(st, a, arms)
    if not os.path.isdir(WD + "/unsloth"): subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", WD + "/unsloth"], timeout=1800)
    st["studio_commit"] = subprocess.run(["git", "-C", WD + "/unsloth", "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip(); tc.join()
    while mdir not in ok and th.is_alive(): time.sleep(5)
    if not ok.get(mdir): st["void"].append("model download"); Y.save(st); summarize(st, a, arms); return 3
    mpath = a.mpath or os.path.join(mdir, os.path.basename(FS[0][0])); Y.capture(WD, bins, "qwen4", mpath, cap["r"][0], st); av = st["argv"]["qwen4"]
    if av["source"] != "studio": st["void"].append("Studio argv not captured")
    tail = av["tail"] + ["--slot-save-path", os.path.join(WD, "dl")]; own = {}
    if a.mode == "func":
        for x in arms: launch(bins, x, mpath, tail, av["env"], "func_%s_%s" % (a.be, x[0]), a.threads, suite, st, "func")
        summarize(st, a, arms)
        if not a.no_bf16:
            th.join(); kld(bins, st, a.be, mpath, os.path.join(bdir, os.path.basename(BF[0][0])), dev) if ok.get(bdir) else st["warn"].append("BF16 download failed")
    else:
        for rd in range(a.rounds):
            if time.time() > end: st["warn"].append("stopped after %d rounds (budget)" % rd); break
            o = [arms[(i + 2 * rd) % len(arms)] for i in range(len(arms))]; o = o[::-1] if rd % 2 else o
            for x in o: launch(bins, x, mpath, *own.get(x[0], (tail, av["env"])), "t_%s_%s_r%d" % (a.be, x[0], rd), a.threads, lambda s, r, rd=rd: (r.update(round=rd), timing(s, r, rd)), st, "time")
            summarize(st, a, arms)
    Y.save(st); summarize(st, a, arms); return 0


if __name__ == "__main__":
    sys.exit(main())
