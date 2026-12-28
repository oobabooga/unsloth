# SPDX-License-Identifier: AGPL-3.0-only
"""inkcpu.py TEXT MODEL OUT NAME=FOLDER:COUNT ... : the reference run that crashed once (Inkling 2 Mini, processor only, 16 threads, 16K context), COUNT starts per package in turn.
Same command as flagkit.py's kld() but one chunk; per start: exit code, library in use, perplexity, hash of all saved logits; every arm against the first good start of the first arm (the package for processors)."""
import array, collections, glob, hashlib, json, math, os, re, struct, subprocess as sp, sys, time
TXT, MD, OUT = map(os.path.abspath, sys.argv[1:4]); A = [(x.split("=")[0], *x.split("=")[1].rsplit(":", 1)) for x in sys.argv[4:]]; R = {n: [] for n, _, _ in A}; REF = None
def rows(f):   # 65 of the saved positions, the first one (= the first number after the prompt half) included
    h = open(f, "rb"); assert h.read(8) == b"_logits_"; nc, nv, ch = struct.unpack("<iii", h.read(12)); base = 20 + 4 * nc * ch; nr = 2 * ((nv + 1) // 2) + 4; n = (os.path.getsize(f) - base) // (2 * nr); assert n > 0, "no numbers saved"; o = {}
    for i in sorted({0, *range(0, n, max(1, n // 64))}):
        h.seek(base + 2 * nr * i); b = h.read(2 * nr); s, m = struct.unpack("<ff", b[:8]); u = array.array("H"); u.frombytes(b[8:8 + 2 * nv]); o[i] = [s * x + m for x in u]
    return n, o
def cmp(a, b):
    k, w, t = [], 0, 0
    for i in a:
        p, q = a[i], b[i]; k.append(sum(math.exp(x) * (x - y) for x, y in zip(p, q))); t += max(range(len(p)), key=p.__getitem__) == max(range(len(q)), key=q.__getitem__)
    return dict(kld_mean=sum(k) / len(k), kld_max=max(k), first_kld=k[0], same_top=t, of=len(a), first_top_diff=max(a[0]) - max(b[0]))
def start(n, d, i):
    global REF
    B = os.path.dirname(glob.glob(d + "/**/llama-perplexity", recursive=True)[0]); ref = OUT + "/ref.bin"; os.path.exists(ref) and os.remove(ref); t = time.time()
    s = sp.Popen([B + "/llama-perplexity", "-m", MD + "/Inkling-2-Mini-UD-Q4_K_XL.gguf", "-f", TXT, "-fa", "on", "-c", "16384", "-b", "512", "--chunks", "1", "-t", str(min(16, os.cpu_count())), "--kl-divergence-base", ref, "-ub", "512", "-dev", "none", "-ngl", "0"], stdout=open(OUT + "/log.txt", "w"), stderr=sp.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=B)); lib = set()
    while s.poll() is None and time.time() - t < 1500:
        try: lib |= set(re.findall(r"libggml-cpu-(\w+)\.so", open("/proc/%d/maps" % s.pid).read()))
        except OSError: pass
        time.sleep(.5)
    s.poll() is None and s.kill(); rc = s.wait(); L = open(OUT + "/log.txt", errors="replace").read(); r = dict(rc=rc, s=round(time.time() - t), lib=sorted(lib), ppl=(re.findall(r"\[1\]\s*([\d.naif-]+)", L) or [None])[0]); rc and open(OUT + "/crash_%s_%d.log" % (n, i), "w").write(L[-20000:])
    if rc == 0:
        h = hashlib.sha256()
        with open(ref, "rb") as f:
            while b := f.read(1 << 24): h.update(b)
        r["hash"] = h.hexdigest()[:12]; known = next((x for x in R[n] if x.get("hash") == r["hash"]), None)
        if known: r["against_ref"] = known["against_ref"]
        else:
            r["places"], v = rows(ref); REF = REF or v; r["against_ref"] = cmp(REF, v)
    return r
for i in range(max(int(c) for _, _, c in A)):
    for n, d, c in A:
        if i < int(c): R[n].append(start(n, d, i)); print("START", n, i, json.dumps(R[n][-1]), flush=True); json.dump(R, open(OUT + "/inkcpu.json", "w"))
for n, x in R.items():
    k = collections.Counter(r["rc"] for r in x); print("INKCPU", n, "starts", len(x), "exit codes", dict(k), "library", sorted({l for r in x for l in r["lib"]}), "hashes", dict(collections.Counter(r.get("hash") for r in x)), "ppl", sorted({str(r["ppl"]) for r in x}), "worst against the package for processors", json.dumps(max((r["against_ref"] for r in x if "against_ref" in r), key=lambda z: z["kld_max"], default=None)), flush=True)
os.path.exists(OUT + "/ref.bin") and os.remove(OUT + "/ref.bin"); print("INKCPU DONE", flush=True)
