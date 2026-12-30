#!/usr/bin/env python3
"""k1293l.py WORK: Qwen4 UD-Q4_K_XL on gfx1151, Linux: the loss on the true next word, 40 blocks of 8,192 tokens of wikitext, three starts per arm (none, tiny change 1 and 2), paired by block. No reference engine.
Arms: none | f32gate = none with a copy of the file whose gate projections hold the same values as FP32 (exact inputs, none of the up-mix kernel) | noup = all switches without GGML_HIP_HC_UPMIX | all.
Written before the run: all minus noup is the up-mix kernel, f32gate minus none is the exact gate alone. A rise of the first by more than two errors that the second does not show speaks for a fault of the kernel; the same rise in both belongs to the exact gate. Accuracy only, no timing."""
import json, math, os, random, re, statistics as st, struct, subprocess, sys, tarfile, time, zipfile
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
def gates_f32(src, dst):   # a copy of the file, the Q8_0 gate projections as FP32 with the same values
    import numpy as np
    f = open(src, "rb"); rd = lambda c: struct.unpack("<" + c, f.read(struct.calcsize(c)))[0]; ss = lambda: f.read(rd("Q")); assert f.read(4) == b"GGUF"; rd("I"); nt, nk = rd("Q"), rd("Q"); Z = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}; al = 32
    def val(t):
        if t == 8: return ss()
        if t == 9:
            u, n = rd("I"), rd("Q")
            if u in Z: f.seek(Z[u]*n, 1)
            else: [val(u) for _ in range(n)]
            return None
        return int.from_bytes(f.read(Z[t]), "little")
    for _ in range(nk): k = ss(); v = val(rd("I")); al = v if k == b"general.alignment" else al
    head = f.tell(); T = []
    for _ in range(nt): k = ss(); d = [rd("Q") for _ in range(rd("I"))]; T.append([k, d, rd("I"), rd("Q")])
    pad = lambda x: (x + al - 1)//al*al; base = pad(f.tell()); end = os.path.getsize(src) - base; T.sort(key=lambda t: t[3]); n = 0; at = 0; P = []
    for i, (k, d, t, o) in enumerate(T):
        size = (T[i + 1][3] if i + 1 < len(T) else end) - o; hit = t == 8 and len(d) == 2 and d[0] == 256 and re.fullmatch(rb"(blk\.\d+\.hc_(attn|ffn)_up|output_hc_up)\.weight", k) is not None; new = 4*d[0]*d[1] if hit else size
        P.append((k, d, 0 if hit else t, at, o, size, hit)); at = pad(at + new); n += hit
    assert n == 81, n
    with open(dst, "wb") as g:
        f.seek(0); g.write(f.read(head))
        for k, d, t, a, *_ in P: g.write(struct.pack("<Q", len(k)) + k + struct.pack("<I", len(d)) + b"".join(struct.pack("<Q", x) for x in d) + struct.pack("<IQ", t, a))
        g.write(b"\0"*(pad(g.tell()) - g.tell())); b2 = g.tell()
        for k, d, t, a, o, size, hit in P:
            g.write(b"\0"*(b2 + a - g.tell())); f.seek(base + o)
            if hit:
                q = np.frombuffer(f.read(d[0]*d[1]//32*34), dtype=np.uint8).reshape(-1, 34); g.write((q[:, :2].copy().view("<f2").astype("<f4")*q[:, 2:].astype(np.int8).astype("<f4")).tobytes())
            else:
                while size > 0: x = f.read(min(size, 1 << 26)); assert x; g.write(x); size -= len(x)
        g.write(b"\0"*(pad(g.tell()) - g.tell()))
    return n
def main():
    B = {k: need(k) for k in ("u", "mv")}; sha = json.load(open(os.path.join(HERE, "model_sha.json"))); m = []
    for n in (1, 2):
        f = "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf" % n; s = {1: "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce", 2: "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"}[n]; d = os.path.join(W, "m", os.path.basename(f)); log(xe.fetch(xe.hf(xe.Q4, xe.NEW, f), d, s)); m.append(d)
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8")); t = os.path.join(W, "text.txt"); open(t, "w", encoding="utf-8").write("\n\n".join([r["d16k"] for r in P["rounds"]] + [r["pp8k"] for r in P["rounds"]])); ref = os.path.join(W, "ref.bin"); out = {}
    z = os.path.join(W, "dl", "wiki.zip"); log(xe.fetch(WIKI[0], z, WIKI[1])); zf = zipfile.ZipFile(z); wt = os.path.join(W, "wiki.txt"); open(wt, "wb").write(zf.read("wikitext-2-raw/wiki.test.raw") + zf.read("wikitext-2-raw/wiki.valid.raw"))
    tiny0 = {}; N = 40; fm = os.path.join(W, "f32", os.path.basename(m[0])); os.makedirs(os.path.dirname(fm), exist_ok=True); log("disk", os.popen("df -h %s | tail -1" % W).read().strip()); log("gate projections as FP32:", gates_f32(m[0], fm)); os.symlink(os.path.abspath(m[1]), os.path.join(os.path.dirname(fm), os.path.basename(m[1])))
    for q in (m[0], fm):
        at = norm_at(q); f = open(q, "r+b"); f.seek(at[0]); tiny0[q] = (at[0], struct.unpack("<%df" % (at[1]//4), f.read(at[1])), f)
    assert tiny0[m[0]][1] == tiny0[fm][1]
    def tiny(q, seed):
        a, w, f = tiny0[q]; G = random.Random(seed); f.seek(a); f.write(struct.pack("<%df" % len(w), *[x*(1 + 1e-6*G.gauss(0, 1)) for x in w] if seed else w)); f.flush(); os.fsync(f.fileno())
    def go(name, q, env, seed):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(env); e["LD_LIBRARY_PATH"] = os.path.dirname(B["u"]) + ":" + e.get("LD_LIBRARY_PATH", ""); tiny(q, seed); t0 = time.time()
        r = subprocess.run([B["u"], "-m", q, "-f", wt, "-c", "8192", "-b", "8192", "--chunks", str(N), "--threads", "16", "--fit", "off", "-ngl", "-1", "--flash-attn", "on", "--ubatch-size", "2048"], env=e, capture_output=True, text=True, errors="replace", timeout=1800); s = r.stdout + "\n" + r.stderr; open(os.path.join(O, name + ".log"), "w").write(s)
        c = [math.log(float(x)) for x in re.findall(r"\[\d+\]([\d.]+),", s)]; u = [c[i]*(i + 1) - (c[i - 1]*i if i else 0) for i in range(len(c))]; out[name] = u; log(name, "rc", r.returncode, "%d s" % (time.time() - t0), "blocks", len(c), "loss %.5f" % c[-1] if c else "", sorted(set(re.findall(r"in one launch \(GGML_HIP_HC_UPMIX=1, \w+\)", s)))); json.dump(out, open(os.path.join(O, "loss.json"), "w"))
    NOUP = {x: v for x, v in ON.items() if x != "GGML_HIP_HC_UPMIX"}; A = {"none": (m[0], BASE), "f32gate": (fm, BASE), "noup": (m[0], NOUP), "all": (m[0], ON)}
    for sd in (0, 1, 2):
        for a, (q, env) in A.items(): go("%s_%d" % (a, sd), q, env, sd)
    mean = {a: [st.mean(out["%s_%d" % (a, sd)][i] for sd in (0, 1, 2) if len(out["%s_%d" % (a, sd)]) == N) for i in range(N)] for a in A if any(len(out["%s_%d" % (a, sd)]) == N for sd in (0, 1, 2))}
    for a, b in (("all", "noup"), ("f32gate", "none"), ("noup", "none"), ("all", "none"), ("all", "f32gate")):
        if a in mean and b in mean: q = [x - y for x, y in zip(mean[a], mean[b])]; log("VERDICT1293L loss %s minus %s: %+.5f +- %.5f, higher in %d of %d blocks" % (a, b, st.mean(q), st.stdev(q)/N**.5, sum(x > 0 for x in q), N))
    log("=== K1293L DONE")
main()
