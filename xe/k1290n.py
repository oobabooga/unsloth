#!/usr/bin/env python3
"""k1290n.py WORK: Qwen4 UD-Q4_K_XL on gfx1151, Linux: are the seven ROCm prompt switches more than rounding? Every comparison stands beside an arm that only changes the first normalization weights by about one millionth (row 1293).
LIMITS, fixed 2026-12-30 05:10 before the run. The switches are fine for 8-bit K/V when (1) KLD of 8 bit with against 8 bit without them is at most 1.2x of the mean of the two tiny-change arms, and
(2) the loss on the true next word, 40 blocks of 8,192 tokens, does not rise by more than 0.002, or by no more than the largest tiny change moves it, whichever is larger. The same two questions are asked for 16-bit K/V, which Studio starts with the switches today. Accuracy only, no timing. No token."""
import json, os, random, re, statistics as st, struct, subprocess, sys, tarfile, time, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import xe
W = os.path.abspath(sys.argv[1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); CH = int(os.environ.get("K_CHUNKS", "10")); MORE = ("GGML_HIP_PROMPT_GFX11", "GGML_HIP_GDN_CHUNK16", "GGML_HIP_LI_WMMA", "GGML_HIP_MM_F32_WMMA", "GGML_HIP_HC_UPMIX", "GGML_HIP_MOE_FFN_WMMA", "GGML_HIP_FA_256_GROUP")
BASE = dict(ROCR_VISIBLE_DEVICES="0", GGML_HIP_HC_PROMPT_FUSE="1", GGML_HIP_STEP_FUSE="1", LLAMA_RS_PENDING_FIRST="1", GGML_CUDA_GET_ROWS_JOIN="1", GGML_CUDA_INPUT_BATCH="1", GGML_CUDA_MOE_REDUCE_COL_GRID="1"); ON = dict(BASE, **{k: "1" for k in MORE})   # Studio's launches of 12-30 (run 52736524049, plan.json)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
def need(k):
    u, s = xe.ASSETS["linux"][k]; z = os.path.join(W, "dl", os.path.basename(u)); log(xe.fetch(u, z, s)); d = os.path.join(W, "bins", k)
    if not os.path.isdir(d): tarfile.open(z).extractall(d)
    p = next(os.path.join(r, "llama-perplexity") for r, _, f in os.walk(d) if "llama-perplexity" in f); return p
WIKI = ("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11")
def norm_at(p):   # place and bytes of the first normalization weights
    f = open(p, "rb"); r = lambda c: struct.unpack("<" + c, f.read(struct.calcsize(c)))[0]; s = lambda: f.read(r("Q")); assert f.read(4) == b"GGUF"; r("I"); nt, nk = r("Q"), r("Q"); Z = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; al = 32
    def val(t):
        if t == 8: return s()
        if t == 9:
            u, n = r("I"), r("Q")
            if u in Z: f.seek(Z[u]*n, 1)
            else: [val(u) for _ in range(n)]
            return None
        return int.from_bytes(f.read(Z[t]), "little")
    for _ in range(nk):
        k = s(); v = val(r("I")); al = v if k == b"general.alignment" else al
    hit = None
    for _ in range(nt):
        k = s(); d = [r("Q") for _ in range(r("I"))]; t, o = r("I"), r("Q")
        if k in (b"blk.0.attn_norm.weight", b"blk.0.hc_attn_norm.weight") and hit is None: assert t == 0; hit = (o, 4*__import__("math").prod(d), k.decode())
    return ((f.tell() + al - 1)//al*al + hit[0], hit[1], hit[2])
def main():
    B = {k: need(k) for k in ("u",)}; sha = json.load(open(os.path.join(HERE, "model_sha.json"))); m = []
    for n in (1, 2):
        f = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf" % n; s = {1: "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce", 2: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"}[n]; d = os.path.join(W, "m", os.path.basename(f)); log(xe.fetch(xe.hf(xe.Q4, xe.NEW, f), d, s)); m.append(d)
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8")); t = os.path.join(W, "text.txt"); open(t, "w", encoding="utf-8").write("\n\n".join([r["d16k"] for r in P["rounds"]] + [r["pp8k"] for r in P["rounds"]])); ref = os.path.join(W, "ref.bin"); out = {}
    z = os.path.join(W, "dl", "wiki.zip"); log(xe.fetch(WIKI[0], z, WIKI[1])); zf = zipfile.ZipFile(z); wt = os.path.join(W, "wiki.txt"); open(wt, "wb").write(zf.read("wikitext-2-raw/wiki.test.raw") + zf.read("wikitext-2-raw/wiki.valid.raw"))
    AT = norm_at(m[0]); f = open(m[0], "r+b"); f.seek(AT[0]); W0 = struct.unpack("<%df" % (AT[1] // 4), f.read(AT[1])); log("tiny change goes into", AT[2], len(W0), "values", W0[:3]); assert 0 < abs(W0[0]) < 1e4
    def tiny(seed):
        G = random.Random(seed); f.seek(AT[0]); f.write(struct.pack("<%df" % len(W0), *[w * (1 + 1e-6 * G.gauss(0, 1)) for w in W0]) if seed else struct.pack("<%df" % len(W0), *W0)); f.flush(); os.fsync(f.fileno())
    Q = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]; L = {"f16_off": (BASE, []), "f16_on": (ON, []), "q8_off": (BASE, Q), "q8_on": (ON, Q)}
    def go(name, arm, seed, text, ch, x):
        env, q = L[arm]; e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(env); e["LD_LIBRARY_PATH"] = os.path.dirname(B["u"]) + ":" + e.get("LD_LIBRARY_PATH", ""); tiny(seed); t0 = time.time()
        r = subprocess.run([B["u"], "-m", m[0], "-f", text, "-c", "8192", "-b", "8192", "--ubatch-size", "2048", "--chunks", str(ch), "--threads", "16", "--fit", "off", "-ngl", "-1", "--flash-attn", "on"] + q + x, env=e, capture_output=True, text=True, errors="replace", timeout=1800); s = r.stdout + "\n" + r.stderr; open(os.path.join(O, name + ".log"), "w").write(s)
        c = [float(v.group(1)) for v in re.finditer(r"^\s*\d+\s+[\d.]+ ±\s+[\d.]+\s+-?[\d.]+ ±\s+[\d.]+\s+(-?[\d.]+) ±", s, re.M)]; p = [__import__("math").log(float(v)) for _, v in re.findall(r"\[(\d+)\]([\d.]+),", s)]; un = lambda c: [c[0]] + [c[i] * (i + 1) - c[i - 1] * i for i in range(1, len(c))] if c else []  # noqa: E731
        out[name] = dict(rc=r.returncode, s=round(time.time() - t0), kld=un(c), loss=un(p)); log(name, "rc", r.returncode, "%d s" % (time.time() - t0), "KLD %.5f" % c[-1] if c else "", "loss %.5f, %d blocks" % (p[-1], len(p)) if p else ""); json.dump(out, open(os.path.join(O, "kldn.json"), "w"), indent=1)
    def pair(d): return "%+.5f +- %.5f" % (st.mean(d), st.stdev(d) / len(d) ** .5) if len(d) > 1 else "none"
    for r in ("q8_off", "f16_off"):
        on = r.replace("off", "on"); go("ref_" + r, r, 0, t, CH, ["--save-all-logits", ref]); k = {}
        for a, sd in ((r, 1), (r, 2), (on, 0), (r, 0)):
            n = "kld_%s__%s_t%d" % (r, a, sd); go(n, a, sd, t, CH, ["--kl-divergence", "--kl-divergence-base", ref]); k[a, sd] = out[n]["kld"]
        if all(k.values()):
            no = (st.mean(k[r, 1]) + st.mean(k[r, 2])) / 2; v = st.mean(k[on, 0]); log("KLD", on, "against", r, "%.5f" % v, "| tiny change %.5f %.5f" % (st.mean(k[r, 1]), st.mean(k[r, 2])), "| %.2fx" % (v / no), "| itself %.6f" % st.mean(k[r, 0]), "|", "OK" if v <= 1.2 * no else "ABOVE ROUNDING")
        os.path.exists(ref) and os.remove(ref)
    for r in ("q8_off", "f16_off"):
        on = r.replace("off", "on"); k = {}
        for a, sd in ((r, 0), (r, 1), (on, 0), (on, 1), (r, 2)): n = "loss_%s_t%d" % (a, sd); go(n, a, sd, wt, 40, []); k[a, sd] = out[n]["loss"]
        if min(len(x) for x in k.values()) == 40:
            d = lambda a, b: [x - y for x, y in zip(k[a], k[b])]; no = [d((r, 1), (r, 0)), d((r, 2), (r, 0)), d((on, 1), (on, 0))]; big = max(abs(st.mean(x)) for x in no); two = [(x + y) / 2 - (u + w + z_) / 3 for x, y, u, w, z_ in zip(k[on, 0], k[on, 1], k[r, 0], k[r, 1], k[r, 2])]
            log("LOSS", on, "minus", r, pair(d((on, 0), (r, 0))), "| all starts", pair(two), "| tiny changes", [pair(x) for x in no], "|", "OK" if st.mean(two) <= max(.002, big) else "WORSE")
    tiny(0); log("=== K1290N DONE")
main()
