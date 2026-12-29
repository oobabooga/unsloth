#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""k1187.py MODEL[,MODEL] [K=V ...] : distribution of the next word at the end of long texts, flash attention on against off, with controls (half the micro-batch, tiny noise on one weight tensor)."""
import glob, json, math, os, random, re, shutil, statistics as st, struct, subprocess as sp, sys, time
H = os.path.dirname(os.path.abspath(__file__)); O = os.path.abspath("out"); os.makedirs(O, exist_ok=True); T0 = time.time(); os.environ.update(a.split("=", 1) for a in sys.argv[2:]); D = os.environ.get("K_D", "/tmp/k1187"); TAG = "b13729-mix-2232914"; PK = os.environ.get("PKG", "linux-x64-cuda13-newer"); os.makedirs(D + "/m", exist_ok=True); U = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % TAG
MODELS = {"q35": ("unsloth/Qwen3.5-4B-GGUF", ["Qwen3.5-4B-UD-Q4_K_XL.gguf"], 512), "g4": ("unsloth/gemma-4-E4B-it-GGUF", ["gemma-4-E4B-it-UD-Q4_K_XL.gguf"], 512), "qw4": ("unsloth/Qwen4-35B-A3B-GGUF", ["UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-0000%d-of-00002.gguf" % i for i in (1, 2)], 512)}
LEN = [tuple(int(y) for y in x.split(":")) for x in os.environ.get("LENS", "8192:8,32768:6,98304:4").split(",")]; E = 128
def say(*a): s = "%6.0f " % (time.time() - T0) + " ".join(map(str, a)); print(s, flush=True); open(O + "/run.txt", "a").write(s + "\n")
def sh(c, die=True, show=700, env=None):
    r = sp.run(c, shell=True, text=True, stdout=sp.PIPE, stderr=sp.STDOUT, errors="replace", executable="/bin/bash", env=env); say("rc=%d $ %s\n%s" % (r.returncode, c[:160], r.stdout[-show:]))
    if r.returncode and die: sys.exit("FAILED")
    return r.stdout
def setup():
    P = D + "/pub"
    if not os.path.exists(P + "/fakld"):
        if os.environ.get("BIN"): P0 = os.environ["BIN"]; os.path.exists(P) or os.symlink(P0, P)
        else:
            sh("mkdir -p %s/p0 && curl -sfL --retry 5 %sapp-%s-%s.tar.gz | tar xz -C %s/p0" % (D, U, TAG, PK, D)); x = os.path.dirname(sh("find %s/p0 -name llama-server -type f" % D).split()[-1]); sh("ln -sfn %s %s; ls %s | head -40" % (x, P, P), show=1500)
        sh("mkdir -p %s/src && curl -sfL --retry 5 %sllama.cpp-source-%s.tar.gz | tar xz --strip-components=1 -C %s/src" % (D, U, TAG, D)); l = [sorted(glob.glob(P + "/" + n + ".so*"))[0] for n in ("libllama", "libggml", "libggml-base")]
        sh("command -v g++ || { (apt-get update -q; apt-get install -y -q g++) > /dev/null 2>&1; command -v g++; }")
        sh("g++ -O2 -w -std=c++17 -I %s/src/include -I %s/src/ggml/include %s/fakld.cpp %s -Wl,-rpath,%s -Wl,--allow-shlib-undefined -lpthread -o %s/fakld" % (D, D, H, " ".join(l), P, P))
    if "cuda" in PK and not os.environ.get("BIN"): sh("%s -m pip install -q --target %s/py 'nvidia-cuda-runtime==13.*' 'nvidia-cublas==13.*' 2>&1 | tail -2" % (sys.executable, D), die=False)
    os.environ["LD_LIBRARY_PATH"] = ":".join([P] + sorted({os.path.dirname(f) for p in ("libcudart.so.13*", "libcublas.so.13*") for f in glob.glob(D + "/py/**/" + p, recursive=True)}) + [d for d in (*os.environ.get("LD_LIBRARY_PATH", "").split(":"), "/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu") if d]); sh(P + "/llama-server --list-devices; nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader", die=False); return P
def libs(P):   # LIBS="F:archive.txz:K=V;B:archive.txz:" : arms with another libggml-cuda.so / libggml-hip.so in a copy of the package
    o = {}
    for x in [y for y in os.environ.get("LIBS", "").split(";") if y]:
        n, a, e = (x.split(":") + ["", ""])[:3]; a = a if os.path.exists(a) else H + "/" + os.path.basename(a); d = "%s/pub_%s" % (D, n); shutil.rmtree(d, ignore_errors=True); os.makedirs(d); r = os.path.realpath(P)
        for f in os.listdir(r): (shutil.copy2 if f == "fakld" else os.symlink)(r + "/" + f, d + "/" + f)
        t = d + "_x"; shutil.rmtree(t, ignore_errors=True); os.makedirs(t); sp.run(["tar", "xJf", a, "-C", t], check=True); f = [y for y in glob.glob(t + "/**/*", recursive=True) if os.path.basename(y) in ("libggml-cuda.so", "libggml-hip.so")]; assert len(f) == 1, f; q = d + "/" + os.path.basename(f[0]); assert os.path.lexists(q), q; os.remove(q); shutil.move(f[0], q); o[n] = (d, dict([e.split("=", 1)]) if e else {}); say("arm", n, a, os.path.getsize(q), o[n][1])
    return o
def fetch(M):
    from huggingface_hub import hf_hub_download as h
    r, fs, ub = MODELS[M]; md = os.environ.get("K_MD") or D + "/m"; return [next(iter(glob.glob(md + "/**/" + os.path.basename(f), recursive=True)), None) or h(r, f, local_dir=md) for f in fs]
def texts(P, M, mp):   # half articles, half source code, cut into pieces of L tokens that do not overlap
    f = "%s/tok_%s.json" % (D, M)
    if os.path.exists(f): return json.load(open(f))
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download as h
    need = sum(L*n for L, n in LEN)//2 + 200000; t = [x for n in ("validation", "test") for x in pq.read_table(h("Salesforce/wikitext", "wikitext-103-raw-v1/%s-00000-of-00001.parquet" % n, repo_type="dataset"))["text"].to_pylist()]; wiki = "".join(t)[:need*6]; src = sorted(glob.glob(D + "/src/src/**/*.cpp", recursive=True) + glob.glob(D + "/src/common/*.cpp") + glob.glob(D + "/src/tools/server/*.cpp")); random.Random(3).shuffle(src); code = "".join("// %s\n" % os.path.basename(x) + open(x, errors="replace").read() for x in src)[:need*5]; o = {}
    for n, s in (("wiki", wiki), ("code", code)):
        g = "%s/%s.txt" % (D, n); open(g, "w").write(s)
        x = sp.run([P + "/fakld", mp, "tok", g], text=True, stdout=sp.PIPE, stderr=sp.DEVNULL).stdout; ids = [int(v) for v in x.split()]; o[n] = ids; say(M, n, "tokens", len(ids))
    json.dump(o, open(f, "w")); return o
def noisy(mp, seed, M):   # a copy with the first normalization weights times 1 + 1e-6 * noise
    from gguf import GGUFReader
    import numpy as np
    d = "%s/n%s_%d" % (D, M, seed); os.makedirs(d, exist_ok=True); out = []; n = 0
    for f in mp:
        o = d + "/" + os.path.basename(f); out.append(o); os.path.lexists(o) and os.remove(o); ts = [t for t in GGUFReader(f).tensors if t.name in ("blk.0.attn_norm.weight", "blk.0.hc_attn_norm.weight")]
        if not ts: os.symlink(os.path.realpath(f), o); continue
        t = ts[0]; assert t.tensor_type.name == "F32", t.tensor_type; sp.run(["cp", "-L", "--reflink=auto", f, o], check=True); os.chmod(o, 0o644); v = np.array(t.data, dtype=np.float32).copy().ravel(); w = (v.astype(np.float64)*(1 + 1e-6*np.random.default_rng(seed).standard_normal(v.size))).astype(np.float32); n = int((w != v).sum())
        with open(o, "r+b") as h: h.seek(int(t.data_offset)); assert h.read(16) == v[:4].tobytes(); h.seek(int(t.data_offset)); h.write(w.tobytes())
    assert n, "nothing changed"; return out[0], d
def boot(f, n): g = random.Random(1); v = sorted(f([g.randrange(n) for _ in range(n)]) for _ in range(2000)); return v[50], v[1949]
def main():
    P = setup(); LB = libs(P); RES = {}; card = {"CUDA_VISIBLE_DEVICES": os.environ.get("CARD", "0"), "CUDA_DEVICE_ORDER": "PCI_BUS_ID"} if "cuda" in PK else {}; SW = dict(x.split("=", 1) for x in os.environ.get("EXTRA", "").split(";") if x)
    for M in sys.argv[1].split(","):
        mp = fetch(M); ub = int(os.environ.get("UB_" + M, MODELS[M][2])); tk = texts(P, M, mp[0]); at = {"wiki": 0, "code": 0}; RES[M] = {}
        nz = {}
        for L, n in LEN:
            z = []
            for i in range(n):
                k = ("wiki", "code")[i % 2]; x = tk[k][at[k]:at[k] + L]; at[k] += L
                if len(x) == L: z += x
            f = "%s/t_%s_%d.bin" % (D, M, L); open(f, "wb").write(struct.pack("<%di" % len(z), *z)); ref = "%s/ref_%s_%d.bin" % (D, M, L); R = {}
            for a in ["R", "R2", "A"] + (["B"] if SW else []) + list(LB) + ["U", "N1", "N2", "N3"]:
                if a in os.environ.get("SKIP", "").split(","): continue
                m = mp[0]
                if a[0] == "N": m, nz[a] = nz.get(a) or noisy(mp, int(a[1]), M); nz[a] = (m, nz[a])
                e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}; e.update(card); e.update(SW if a == "B" else {}); Q = P
                if a in LB: Q = LB[a][0]; e.update(LB[a][1]); e["LD_LIBRARY_PATH"] = Q + ":" + e["LD_LIBRARY_PATH"]; e["FAKLD_LOG"] = "1"
                t = sp.run([Q + "/fakld", m, "on" if a in ("A", "B") or a in LB else "off", str(ub//2 if a == "U" else ub), str(L), str(E), f, ref, "write" if a == "R" else "read"], text=True, stdout=sp.PIPE, stderr=sp.STDOUT, errors="replace", env=e).stdout
                r = [dict(kld=float(x[0]), loss=float(x[1]), ref=float(x[2]), same=int(x[3])) for x in re.findall(r"^ROW text \d+ n \d+ kld (\S+) median \S+ loss (\S+) ref (\S+) same (\d+)", t, re.M)]; sp_ = re.findall(r"^SPEED (\S+)", t, re.M); say(M, L, a, "kld", ["%.2e" % x["kld"] for x in r], "same first word %.3f" % (sum(x["same"] for x in r)/max(1, len(r)*E)), "loss %+.5f" % (st.mean(x["loss"] - x["ref"] for x in r) if r and a != "R" else 0), "speed", sp_, sorted(set(re.findall(r"TEST: .*", t)))[:4] if a in LB else "")
                if "FAKLD DONE" not in t: say("NO RESULT", t[-900:]); R = None if a == "R" else R
                else: R[a] = dict(rows=r, speed=float(sp_[0]))
                if R is None: break
            os.path.exists(ref) and os.remove(ref); RES[M][L] = R; json.dump(RES, open(O + "/k1187_%s.json" % sys.argv[1].replace(",", "_"), "w"))
            C = [c for c in ("U", "N1", "N2", "N3") if R and c in R]
            if not R or "A" not in R or len(C) < 3: say("VERDICT_1187", M, L, "VOID"); continue
            k = lambda a, I=None: st.mean(R[a]["rows"][i]["kld"] for i in (I or range(len(R[a]["rows"])))); N = len(R["A"]["rows"])
            for a in [x for x in ("A", "B", *LB) if x in R]:
                q = lambda I=None: k(a, I)/max(1e-12, st.mean(k(c, I) for c in C)); lo, hi = boot(q, N); big = k(a)/max(1e-12, max(k(c) for c in C)); hit = q() >= 2 and big >= 1.5 and lo > 1
                say("VERDICT_1187 %s %d %s %s | KLD %.3e, controls %s | %.2fx of their mean (95%% %.2f to %.2f), %.2fx of the largest | same call again %.1e | true word %+.5f nats, controls %s | speed %.0f, flash attention off %.0f" % (M, L, a, "FINDING" if hit else "no finding", k(a), " ".join("%s %.3e" % (c, k(c)) for c in C), q(), lo, hi, big, k("R2") if "R2" in R else -1, st.mean(x["loss"] - x["ref"] for x in R[a]["rows"]), " ".join("%+.5f" % st.mean(x["loss"] - x["ref"] for x in R[c]["rows"]) for c in C), R[a]["speed"], R["R"]["speed"]) + (" | speed against A %.3fx" % (R[a]["speed"]/R["A"]["speed"]) if a != "A" else ""))
        for m, d in nz.values(): shutil.rmtree(d, ignore_errors=True)
    say("=== K1187 DONE")
main()
