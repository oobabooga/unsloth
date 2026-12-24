"""Real-weight slice of DeepSeek-V4.1-Flash by HTTP range requests: chosen layers (renumbered), first K experts.

python mkslice.py --out DIR --layers 0,1,2,3,20,21,24,25 --experts 384 [--gguf UD-IQ1_S] [--repo unsloth/DeepSeek-V4.1-Flash-1214]
Every tensor is byte-identical to the release, except: experts and router cut to the first K, and the engram table,
which is a sparse hole (zero rows): lookups cost what they cost, the values are not real."""
import argparse, json, os, re, struct, time
from concurrent.futures import ThreadPoolExecutor
import requests
from huggingface_hub import HfApi, hf_hub_url

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--layers", default="0,1,2,3,20,21,24,25")
ap.add_argument("--experts", type=int, default=384)
ap.add_argument("--gguf", default="")
ap.add_argument("--repo", default="unsloth/DeepSeek-V4.1-Flash-1214")
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--meta", default="", help="folder that already holds the index, config and tokenizer files")
ap.add_argument("--dry", action="store_true", help="sizes only")
a = ap.parse_args()
LAYERS = [int(x) for x in a.layers.split(",")]
NEW = {l: i for i, l in enumerate(LAYERS)}
K = a.experts
TOK = os.environ.get("HF_TOKEN")
H = {"Authorization": f"Bearer {TOK}"} if TOK else {}
REPO = a.repo + ("-GGUF" if a.gguf else "")
if not a.dry:
    os.makedirs(a.out, exist_ok=True)
sess = requests.Session()
sess.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=64))
_URL = {}


def where(f, fresh=False):
    """The file's CDN address, asked once per file (a range request per Hub call would hit the anonymous limit)."""
    if fresh or f not in _URL or time.time() - _URL[f][1] > 1500:
        r = sess.get(hf_hub_url(REPO, f), headers={**H, "Range": "bytes=0-0"}, timeout=60, allow_redirects=False)
        _URL[f] = (requests.compat.urljoin(r.url, r.headers["Location"]) if r.is_redirect else r.url, time.time())
    return _URL[f][0]


def rng(f, lo, n):
    err = None
    for t in range(8):
        try:
            u = where(f, t > 0)
            h = H if u.startswith("https://huggingface.co/") else {}
            r = sess.get(u, headers={**h, "Range": f"bytes={lo}-{lo + n - 1}"}, timeout=120)
            if r.status_code == 206 and len(r.content) == n:
                return r.content
            err = f"{r.status_code} {len(r.content)}"
        except Exception as e:
            err = repr(e)
        time.sleep(1.5 * (t + 1))
    raise RuntimeError(f"range {f} {lo}+{n}: {err}")


def small(f):
    if a.meta:
        return os.path.join(a.meta, f)
    p = os.path.join(a.out, "." + f)
    os.makedirs(a.out, exist_ok=True)
    with open(p, "wb") as o:
        o.write(sess.get(hf_hub_url(REPO, f), headers=H, timeout=300).content)
    return p


def slice_cfg(cfg):
    t = cfg["text_config"]
    n = len(LAYERS)
    t["num_hidden_layers"] = n
    t["compress_ratios"] = [t["compress_ratios"][l] for l in LAYERS]
    for k in ("kv_source_layer_ids", "index_source_layer_ids"):
        t[k] = [NEW[l] for l in t[k] if l in NEW]
    t["candidate_source_layer_id"] = NEW.get(t["candidate_source_layer_id"], -1)
    ids = t["engram_layer_ids"]
    # the hash primes follow the order of the engram layers and the seeds follow the layer id
    assert [l for l in LAYERS if l in ids] in ([], ids[:1]), "only the first engram layer keeps its hash primes"
    assert all(NEW[l] == l for l in LAYERS if l in ids), "an engram layer must keep its number"
    t["engram_num_embeddings"] = [r for l, r in zip(ids, t["engram_num_embeddings"]) if l in NEW]
    t["engram_layer_ids"] = [NEW[l] for l in ids if l in NEW]
    t["num_nextn_predict_layers"] = 0
    t["dspark_target_layer_ids"] = []
    t["n_routed_experts"] = K
    for i in range(n):  # every reader has its source before it
        if t["compress_ratios"][i]:
            src = [s for s in t["kv_source_layer_ids"] if s <= i]
            assert src and t["compress_ratios"][src[-1]] == t["compress_ratios"][i], i
    return cfg


CHECK = []  # (path, [(source file, source offset, nbytes, offset in our file)], expected size)
WIDTH = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1}
BLOCK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 13: (256, 176), 14: (256, 210), 16: (256, 66), 19: (256, 50), 20: (32, 18)}


def verify(per_file=12, chunk=1 << 20):
    """Sizes against shape x dtype happen while writing. Here: file size, sha256 of each file, and `per_file` random
    pieces fetched a second time (new Hub request, new CDN address) and compared with the bytes on disk."""
    import hashlib, random
    rnd, report, bad = random.Random(1), [], 0
    for path, jobs, size in CHECK:
        got = os.path.getsize(path)
        same = tried = 0
        fd = os.open(path, os.O_RDONLY)
        for f, s, n, d in rnd.sample(jobs, min(per_file, len(jobs))):
            k = min(n, chunk)
            o = rnd.randrange(0, n - k + 1)
            where(f, True)
            tried += 1
            same += hashlib.sha256(rng(f, s + o, k)).digest() == hashlib.sha256(os.pread(fd, k, d + o)).digest()
        h = hashlib.sha256()
        if jobs:  # the engram table is a hole: nothing to hash
            for o in range(0, got, 1 << 24):
                h.update(os.pread(fd, 1 << 24, o))
        os.close(fd)
        bad += got != size or same != tried
        report.append(dict(file=os.path.basename(path), bytes=got, expected=size, refetched=tried, equal=same, sha256=h.hexdigest() if jobs else "hole"))
        print("VERIFY", json.dumps(report[-1]), flush=True)
    with open(os.path.join(a.out, "verify.json"), "w") as f:
        json.dump(report, f, indent=1)
    assert not bad, "a fetched file differs from the Hub"


def fetch(jobs, fd):
    """jobs: (file, src offset, nbytes, dst offset); neighbours are merged up to 32 MB."""
    CH = 32 << 20
    merged = []
    for f, s, n, d in sorted(jobs):
        m = merged[-1] if merged else None
        if m and m[0] == f and m[1] + m[2] == s and m[2] + n <= CH:
            m[2] += n
            m[3].append((n, d))
            continue
        while n > CH:
            merged.append([f, s, CH, [(CH, d)]])
            s, d, n = s + CH, d + CH, n - CH
        merged.append([f, s, n, [(n, d)]])
    total, t0, done = sum(m[2] for m in merged), time.time(), [0]

    def one(m):
        b, o = rng(m[0], m[1], m[2]), 0
        for n, d in m[3]:
            os.pwrite(fd, b[o:o + n], d)
            o += n
        done[0] += m[2]

    with ThreadPoolExecutor(a.threads) as ex:
        for i, _ in enumerate(ex.map(one, merged)):
            if i % 200 == 0:
                print(f"{done[0] / 1e9:.1f}/{total / 1e9:.1f} GB {time.time() - t0:.0f}s", flush=True)
    print(f"fetched {total / 1e9:.2f} GB in {time.time() - t0:.0f}s, {len(merged)} requests", flush=True)


def release():
    wm = json.load(open(small("model.safetensors.index.json")))["weight_map"]
    keep = {}
    for k in wm:
        m = re.match(r"layers\.(\d+)\.(.*)", k)
        if not m:
            if k in ("embed.weight", "head.weight", "norm.weight"):
                keep[k] = k
            continue
        l, rest = int(m[1]), m[2]
        e = re.match(r"ffn\.experts\.(\d+)\.", rest)
        if l in NEW and not (e and int(e[1]) >= K):
            keep[k] = f"layers.{NEW[l]}.{rest}"
    hd = {}
    for f in sorted({wm[k] for k in keep}):
        n = struct.unpack("<Q", rng(f, 0, 8))[0]
        hd[f] = (8 + n, json.loads(rng(f, 8, n)))
    parts = {}  # part -> [(name, dtype, shape, nbytes, src)]
    for k, new in keep.items():
        base, h = hd[wm[k]]
        lo, hi = h[k]["data_offsets"]
        shape = list(h[k]["shape"])
        n = WIDTH[h[k]["dtype"]]
        for x in shape:
            n *= x
        assert n == hi - lo, (k, h[k])
        if ".ffn.gate." in k and shape[0] == 384:
            hi = lo + (hi - lo) // 384 * K
            shape[0] = K
        table = ".engram.embed." in k
        m = re.match(r"layers\.(\d+)\.", new)
        part = "engram" if table else ("rest" if not m else f"layer{int(m[1]):02d}")
        parts.setdefault(part, []).append((new, h[k]["dtype"], shape, hi - lo, None if table else (wm[k], base + lo)))
    index, total = {}, 0
    for i, p in enumerate(sorted(parts)):
        fn = f"model-{i + 1:05d}-of-{len(parts):05d}.safetensors"
        off, head, jobs = 0, {}, []
        for name, dt, shape, n, src in parts[p]:
            head[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
            if src:
                jobs.append((src[0], src[1], n, off))
            off += n
            index[name] = fn
        total += off
        print(f"{fn} {p}: {off / 1e9:.2f} GB, {len(parts[p])} tensors", flush=True)
        if a.dry:
            continue
        hb = json.dumps(head).encode()
        hb += b" " * (-len(hb) % 8)
        fd = os.open(os.path.join(a.out, fn), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
        os.pwrite(fd, struct.pack("<Q", len(hb)) + hb, 0)
        os.ftruncate(fd, 8 + len(hb) + off)
        jobs = [(f, s, n, d + 8 + len(hb)) for f, s, n, d in jobs]
        if jobs:
            fetch(jobs, fd)
        os.close(fd)
        CHECK.append((os.path.join(a.out, fn), jobs, 8 + len(hb) + off))
    if a.dry:
        return
    with open(os.path.join(a.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": index}, f)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        with open(small(f), "rb") as s, open(os.path.join(a.out, f), "wb") as o:
            o.write(s.read())
    cfg = slice_cfg(json.load(open(os.path.join(a.out, "config.json"))))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)


# ---- GGUF: the key/value block is copied byte for byte except the keys the slice changes ----
FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Rd:
    def __init__(self, b):
        self.b, self.p = b, 0

    def u(self, f):
        v = struct.unpack_from(f, self.b, self.p)[0]
        self.p += struct.calcsize(f)
        return v

    def str(self):
        n = self.u("<Q")
        if self.p + n > len(self.b):
            raise IndexError
        v = self.b[self.p:self.p + n]
        self.p += n
        return v.decode("utf-8", "replace")

    def val(self, t):
        if t == 8:
            return self.str()
        if t == 9:
            et, n = self.u("<I"), self.u("<Q")
            if et == 8:
                return ("arr", 8, [self.str() for _ in range(n)])
            f = f"<{n}{FMT[et][1]}"
            v = list(struct.unpack_from(f, self.b, self.p))
            self.p += struct.calcsize(f)
            return ("arr", et, v)
        return self.u(FMT[t])


def gguf_head(f, size):
    n = min(size, 8 << 20)
    while True:
        b = rng(f, 0, n)
        r = Rd(b)
        try:
            assert b[:4] == b"GGUF"
            r.p = 8
            nt, nk = r.u("<Q"), r.u("<Q")
            kv, ts = {}, []
            for _ in range(nk):
                s = r.p
                key, t = r.str(), r.u("<I")
                v = r.val(t)
                kv[key] = (t, v, b[s:r.p])
            for _ in range(nt):
                name, nd = r.str(), r.u("<I")
                dims = [r.u("<Q") for _ in range(nd)]
                ts.append([name, dims, r.u("<I"), r.u("<Q")])
            al = kv["general.alignment"][1] if "general.alignment" in kv else 32
            data = -(-r.p // al) * al
            o = sorted(ts, key=lambda t: t[3])
            for t, nx in zip(o, o[1:] + [None]):
                t.append((nx[3] if nx else size - data) - t[3])
            return kv, ts, data
        except (struct.error, IndexError):
            assert n < size, f
            n = min(size, n * 4)


def enc(key, t, v):
    k = key.encode()
    o = struct.pack("<Q", len(k)) + k + struct.pack("<I", t)
    if t == 9:
        _, et, vals = v
        return o + struct.pack("<IQ", et, len(vals)) + struct.pack(f"<{len(vals)}{FMT[et][1]}", *vals)
    return o + struct.pack(FMT[t], v)


def write_gguf(path, kvb, nk, tensors, sparse=False):
    """tensors: (name, dims, type, nbytes, src file, src offset)"""
    info, off, jobs = b"", 0, []
    for name, dims, ty, n, f, s in tensors:
        nb = name.encode()
        info += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        info += struct.pack("<IQ", ty, off)
        jobs.append((f, s, n, off))
        off += -(-n // 32) * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), nk) + kvb + info
    head += b"\0" * (-len(head) % 32)
    print(f"{path}: {off / 1e9:.2f} GB, {len(tensors)} tensors", flush=True)
    if a.dry:
        return
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o644)
    os.pwrite(fd, head, 0)
    os.ftruncate(fd, len(head) + off)
    jobs = [(f, s, n, d + len(head)) for f, s, n, d in jobs] if tensors and not sparse else []
    if jobs:
        fetch(jobs, fd)
    os.close(fd)
    CHECK.append((path, jobs, len(head) + off))


def gguf_slice():
    files = sorted((s.rfilename, s.size) for s in HfApi().model_info(REPO, files_metadata=True).siblings
                   if s.rfilename.startswith(a.gguf + "/") and s.rfilename.endswith(".gguf"))
    kv, allt = None, []
    for f, size in files:
        k, ts, data = gguf_head(f, size)
        kv = kv or k
        allt += [(n, d, t, nb, f, data + o) for n, d, t, o, nb in ts]
    A = "deepseek41."
    g = lambda k: kv[A + k][1]
    et = lambda k: g(k)[1]
    per = (g("ple.ngram_size") - 1) * g("ple.heads_per_ngram")
    ple = g("ple.layers")[2]
    keep_ple = [l for l in ple if l in NEW]
    assert keep_ple == ple[:len(keep_ple)] and all(NEW[l] == l for l in keep_ple)
    n_all = g("block_count")
    heads = per * len(keep_ple)
    sub = lambda k: ("arr", et(k), [NEW[l] for l in g(k)[2] if l in NEW])
    new = {"block_count": len(LAYERS), "expert_count": K,
           "attention.kv_source_layers": sub("attention.kv_source_layers"),
           "attention.indexer.source_layers": sub("attention.indexer.source_layers"),
           "attention.indexer.candidate_source_layer": NEW.get(g("attention.indexer.candidate_source_layer"), 0),
           "ple.layers": sub("ple.layers"),
           "ple.layer_multipliers": ("arr", et("ple.layer_multipliers"), g("ple.layer_multipliers")[2][:g("ple.ngram_size") * len(keep_ple)]),
           "ple.head_offsets": ("arr", et("ple.head_offsets"), g("ple.head_offsets")[2][:heads]),
           "ple.head_vocab_sizes": ("arr", et("ple.head_vocab_sizes"), g("ple.head_vocab_sizes")[2][:heads])}
    for k, (t, v, _) in kv.items():  # the per-layer arrays (compress ratios, clamps)
        s = k[len(A):]
        if k.startswith(A) and t == 9 and s not in new and n_all <= len(v[2]) <= n_all + 3:
            new[s] = ("arr", v[1], [v[2][l] for l in LAYERS])
            print("per-layer key", k, new[s][2])
    blob, nk = b"", 0
    for k, (t, v, raw) in kv.items():
        if k.startswith("split."):
            continue
        s = k[len(A):] if k.startswith(A) else None
        if s and not keep_ple and (s.startswith(("ple.", "engram.")) or s == "embedding_length_per_layer_input"):
            continue
        if s and s.startswith("attention.indexer.candidate") and g("attention.indexer.candidate_source_layer") not in NEW:
            continue
        blob += enc(k, t, new[s]) if s in new else raw
        nk += 1
    split = lambda i, n: enc("split.no", 2, i) + enc("split.count", 2, 3) + enc("split.tensors.count", 5, n)
    body, table = [], []
    for name, dims, ty, nb, f, s in allt:
        if name == "per_layer_token_embd.weight":
            if keep_ple:
                rows = sum(g("ple.head_vocab_sizes")[2][:heads])
                table.append((name, dims[:-1] + [rows], ty, nb // dims[-1] * rows, f, s))
            continue
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if m:
            if int(m[1]) not in NEW:
                continue
            name = f"blk.{NEW[int(m[1])]}.{m[2]}"
        if dims[-1] == 384 and any(x in name for x in ("_exps", "ffn_gate_inp", "exp_probs")):
            width = {0: 4, 30: 2}.get(ty)
            if width:  # nbytes counts the padding up to the next tensor
                nb = width
                for d in dims:
                    nb *= d
            assert nb % 384 == 0, (name, dims, ty, nb)
            nb, dims = nb // 384 * K, dims[:-1] + [K]
        per_block, width = BLOCK[ty]
        n = 1
        for d in dims:
            n *= d
        assert dims[0] % per_block == 0 and 0 <= nb - n // per_block * width < 32, (name, dims, ty, nb)  # < 32: padding
        body.append((name, dims, ty, nb, f, s))
    total, stem = len(body) + len(table), os.path.join(a.out, f"slice-{a.gguf}")
    write_gguf(f"{stem}-00001-of-00003.gguf", blob + split(0, total), nk + 3, [])
    write_gguf(f"{stem}-00002-of-00003.gguf", split(1, total), 3, body)
    write_gguf(f"{stem}-00003-of-00003.gguf", split(2, total), 3, table, sparse=True)
    if not a.dry:
        with open(os.path.join(a.out, "tensors.json"), "w") as f:
            json.dump([(n, d, t, b) for n, d, t, b, *_ in body + table], f)


(gguf_slice if a.gguf else release)()
if not a.dry:
    verify()
print("DONE", flush=True)
