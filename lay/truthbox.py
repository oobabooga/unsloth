#!/usr/bin/env python3
"""truthbox.py --work DIR [--r15 r15.txz] [--nv] [--min N]: Qwen4 UD-Q4_K_XL, Vulkan against the CPU on chat-rendered and raw text, teacher forced, every position.
References: this file on the CPU and the Q8_0 file on the CPU, both by the plain upstream b13559 release. Arms: r14.2, upstream b13559 and, when given, r15, each with its fusions on and off
and at two micro-batches. The Vulkan arms never see how the references were made. Correctness only, no timing."""
import argparse, csv, glob, hashlib, json, math, os, re, shutil, subprocess, sys, tarfile, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--work", default="."); ap.add_argument("--r15"); ap.add_argument("--nv", action="store_true"); ap.add_argument("--min", type=int, default=110); ap.add_argument("--noq8", action="store_true"); ap.add_argument("--ngl", default="99"); ap.add_argument("--short", action="store_true"); ap.add_argument("--vkref", action="store_true"); ap.add_argument("--threads", type=int, default=0); ap.add_argument("--keep"); ap.add_argument("--cut", default="4096"); ap.add_argument("--kit"); ap.add_argument("--model"); ap.add_argument("--refs", action="store_true"); A = ap.parse_args()
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(A.work); O = W + "/out"; T0 = time.time(); os.makedirs(O, exist_ok=True)
for d in ("dl", "m", "bins", "t"): os.makedirs(W + "/" + d, exist_ok=True)
st = {"void": [], "arms": {}}
def shasum(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def log(*a): print("[%5d]" % (time.time() - T0), *a, flush=True)
def save(): json.dump(st, open(O + "/truth.json", "w"), indent=1)
def left(): return A.min - (time.time() - T0) / 60
def find(n):
    for r in (H, W, os.getcwd(), "/content"):
        for p in glob.glob(r + "/**/" + n, recursive=True): return p
def end(rc): save(); open(O + "/SUMMARY.md", "w").write("void: %s\n\n" % st["void"] + "\n".join("%-34s %s" % (k, json.dumps(v)) for k, v in st["arms"].items()) + "\n"); print(open(O + "/SUMMARY.md").read()); sys.exit(rc)
def fetch(url, p, sha=None):
    if os.path.exists(p + ".ok"): return
    k = os.path.join(A.kit or "/none", os.path.basename(p))
    if os.path.exists(k): shutil.copy(k, p); open(p + ".ok", "w").close(); return
    for k in range(6):
        if subprocess.call(["curl", "-sfL", "-C", "-", "--retry", "5", "--connect-timeout", "30", "-o", p, url]) == 0: break
        time.sleep(10)
    if sha and shasum(p) != sha: st["void"].append("sha256 " + p); end(1)
    open(p + ".ok", "w").close(); log("have", os.path.basename(p), os.path.getsize(p))
UP = "https://github.com/ggml-org/llama.cpp/releases/download/b13559/llama-b13559-bin-ubuntu-vulkan-x64.tar.gz"
R142 = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/app-b13171-mix-036ab38-linux-x64-vulkan.tar.gz"; R142S = "92d24cc46f558e7c51b5233b97bea71b9a736ba904e91cf7114f34022b48e586"
def unpack(p, d):
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d); subprocess.check_call(["tar", "xf", p, "-C", d])
    x = glob.glob(d + "/**/llama-perplexity", recursive=True); return os.path.dirname(x[0]) if x else d
fetch(UP, W + "/dl/up.tgz"); fetch(R142, W + "/dl/r142.tgz", R142S); B = {"up": unpack(W + "/dl/up.tgz", W + "/bins/up"), "r142": unpack(W + "/dl/r142.tgz", W + "/bins/r142")}
if A.r15:   # the r15 libraries as a patch against the public b13559 release, + texts
    if not (A.kit and os.path.exists(A.kit + "/r15.tar")): subprocess.call("command -v zstd > /dev/null || (apt-get update -qq; apt-get install -y -qq zstd) > %s/zstd.log 2>&1" % O, shell=True)
    with open(W + "/dl/base.bin", "wb") as z:
        for q in ("libggml-vulkan.so", "libllama.so.1", "libllama-common.so.1", "libggml-base.so.1", "libggml-cpu-haswell.so", "libmtmd.so.1"): z.write(open(B["up"] + "/" + q, "rb").read())
    if A.kit and os.path.exists(A.kit + "/r15.tar"): shutil.copy(A.kit + "/r15.tar", W + "/dl/r15.tar")
    else: subprocess.check_call(["zstd", "-d", "-q", "-f", "--long=27", "--patch-from=" + W + "/dl/base.bin", find("r15.zpatch"), "-o", W + "/dl/r15.tar"])
    if hashlib.sha256(open(W + "/dl/r15.tar", "rb").read()).hexdigest() != "42fa7949c914c1c1dd14cc05ff1d8f7cd8cfd7b9997896cdc58122b24df3f02a": st["void"].append("r15 patch"); end(1)
    B["r15"] = unpack(W + "/dl/r15.tar", W + "/bins/r15"); shutil.move(B["r15"] + "/libppl_up.so_", W + "/libppl_up.so")
shutil.copytree(B["up"], W + "/bins/pos", dirs_exist_ok=True); f = os.path.realpath(W + "/bins/pos/libllama-perplexity-impl.so"); shutil.copy(find("libppl_up.so"), f); B["up"] = W + "/bins/pos"   # + PPL_SPECIAL and the per-position CSV
if A.r15 and find("libppl_r15.so"): shutil.copy(find("libppl_r15.so"), os.path.realpath(B["r15"] + "/libllama-perplexity-impl.so"))
VKENV = {}
if A.nv:
    if A.kit and os.path.exists(A.kit + "/libvulkan.so.1"): [shutil.copy(A.kit + "/libvulkan.so.1", b) for b in B.values()]
    else: subprocess.call("ldconfig -p | grep -q libvulkan.so.1 || (apt-get update -qq; apt-get install -y -qq libvulkan1) > %s/apt.log 2>&1" % O, shell=True)
    lib = [d for d in ("/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu") if glob.glob(d + "/libGLX_nvidia.so*")]; ver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).split()[0]
    def icd(d): open(W + "/icd.json", "w").write('{"file_format_version":"1.0.0","ICD":{"library_path":"%s/libGLX_nvidia.so.0","api_version":"1.4.0"}}' % d); return {"VK_ICD_FILENAMES": W + "/icd.json", "VK_DRIVER_FILES": W + "/icd.json", "NVLIB": d}
    if lib: VKENV = icd(lib[0])
def env(b, e):
    x = {**os.environ, **VKENV, **e}; x["LD_LIBRARY_PATH"] = b + (":" + VKENV["NVLIB"] if VKENV else "") + ":" + os.environ.get("LD_LIBRARY_PATH", ""); return x
def devices(b): r = subprocess.run([b + "/llama-server", "--list-devices"], capture_output=True, text=True, env=env(b, {})); return r.stdout + r.stderr
t = devices(B["up"])
if A.nv and "NVIDIA" not in t:
    for base in ("https://us.download.nvidia.com/tesla/", "https://us.download.nvidia.com/XFree86/Linux-x86_64/"):
        if subprocess.call("cd %s/dl && curl -sfL -o d.run %s%s/NVIDIA-Linux-x86_64-%s.run && rm -rf drv && sh d.run --extract-only --target drv > /dev/null" % (W, base, ver, ver), shell=True) == 0:
            d = W + "/dl/drv"
            for p in glob.glob(d + "/*.so." + ver):
                s = p[:-len(ver) - 1]
                for q in (s, s + ".0", s + ".1"):
                    if not os.path.exists(q): os.symlink(p, q)
            VKENV = icd(d); t = devices(B["up"]); break
st["devices"] = t[-700:]; log(t[-700:])
if "Vulkan0" not in t: st["void"].append("no Vulkan device"); end(1)
R = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/"
Q4 = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"), ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")]
Q8 = [("Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", "6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04"), ("Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf", "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")]
def get(fs):
    if A.model: return A.model
    n = os.path.basename(fs[0][0])   # already on the machine?
    for r in ("/root/w/models",):
        for p in glob.glob(r + "/**/" + n, recursive=True):
            q = [os.path.join(os.path.dirname(p), os.path.basename(x[0])) for x in fs]
            if all(os.path.exists(x) for x in q) and shasum(p) == fs[0][1]: log("found", p); return p
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex: list(ex.map(lambda x: fetch(R + x[0], W + "/m/" + os.path.basename(x[0]), x[1]), fs))
    return W + "/m/" + os.path.basename(fs[0][0])
import threading
m4 = get(Q4); box = {}; th = None
if not A.noq8: th = threading.Thread(target=lambda: box.update(m=get(Q8)), daemon=True); th.start()
# chat text: the model's own chat template, special tokens kept, answers by the CPU-free path of the plain upstream build with every fusion off
S5 = ["HC_DOWN_SILU", "QK_RMS_PAIR", "GDN_BETA_GATE", "HC_POST_NORM", "HC_UP_PRE"]; ON = {"GGML_VK_" + k: "1" for k in S5}; NF = {"GGML_VK_DISABLE_FUSION": "1"}; NC = {"GGML_VK_DISABLE_CODEGEN": "1"}; NM = {"GGML_VK_DISABLE_COOPMAT": "1"}
wiki = open(find("wiki.test.raw"), encoding="utf-8").read(); chat = O + "/chat.txt"; PORT = 18931
CQ = ["Summarise the text above in one paragraph.", "List the main people and places in the text above and say what each one is known for.", "Write five quiz questions with answers about the text above.", "Explain the text above to a ten year old child."]
def http(path, body): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900).read())
if not os.path.exists(chat):
    p = subprocess.Popen([B["up"] + "/llama-server", "-m", m4, "--port", str(PORT), "-c", "8192", "--parallel", "1", "-ngl", A.ngl, "--fit", "off", "-fa", "on", "--jinja", "-dev", "Vulkan0"], stdout=open(O + "/chat_server.log", "w"), stderr=subprocess.STDOUT, env=env(B["up"], NF)); X = []
    try:
        for _ in range(600):
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=5); break
            except Exception: time.sleep(2)
        for q in range(20):
            doc = wiki[30000 + 40000 * q:][:1700]; z = http("/apply-template", {"messages": [{"role": "user", "content": doc + "\n\n" + CQ[q % 4]}]})["prompt"]; X.append(z + http("/completion", {"prompt": z, "n_predict": 700, "temperature": 0})["content"] + "<|im_end|>\n")
    except Exception as ex: st["void"].append("chat text: %r" % ex); end(1)
    finally: p.kill(); p.wait()
    open(chat, "w").write("".join(X)); log("chat text", len("".join(X)))
F = {"chat": (chat, 9), "raw": (find("wiki.test.raw"), 5)}; C = 2048
def run(fk, name, b, e, ub, ref, base=False, cpu=False, model=None):
    if left() < 6: log("skip", name, "no time"); st["void"].append("skipped %s %s" % (fk, name)) if "ub512" in name else None; return
    tag = "%s_%s" % (fk, name); lf = O + "/%s.log" % tag; cs = O + "/%s.csv" % tag; nth = str(A.threads or min(16, os.cpu_count()))
    c = [b + "/llama-perplexity", "-m", model or m4, "-fa", "on", "-f", F[fk][0], "-c", str(C), "-b", str(C), "-ub", str(ub), "--chunks", str(F[fk][1]), "--fit", "off", "-t", nth] + (["-dev", "none", "-ngl", "0", "--no-op-offload"] if cpu else ["-dev", "Vulkan0", "-ngl", A.ngl]) + ["--kl-divergence-base", ref] + ([] if base else ["--kl-divergence"])
    t0 = time.time()
    try: rc = subprocess.run(c, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=env(b, {"PPL_SPECIAL": "1", "PPL_POS_CSV": cs, **e}), timeout=3000).returncode
    except subprocess.TimeoutExpired: rc = 124
    x = open(lf, errors="replace").read(); g = lambda q: (re.findall(q, x) or [None])[-1]
    r = {"rc": rc, "s": round(time.time() - t0), "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)")}
    if not base:
        r.update(mean=g(r"Mean\s+KLD:\s*(-?[\d.]+)"), median=g(r"Median\s+KLD:\s*(-?[\d.]+)"), p99=g(r"99.0%\s+KLD:\s*(-?[\d.]+)"), max=g(r"Maximum KLD:\s*([\d.]+)"), top1=g(r"Same top p:\s*([\d.]+)"))
        if os.path.exists(cs) and os.path.getsize(cs):
            z = list(csv.reader(open(cs))); r["over1"] = sum(float(q[3]) > 1 for q in z); r["n"] = len(z)
    if rc: st["void"].append("%s rc %s" % (tag, rc)); log(x[-600:])
    st["arms"][tag] = r; log(tag, json.dumps(r)); save()
def arms(fk, rk, ref, full):
    L = [("cpu_ub256", "up", {}, 256, True), ("up_on_ub512", "up", {}, 512, False), ("up_nofuse_ub512", "up", NF, 512, False), ("r142_on_ub512", "r142", ON, 512, False), ("r142_nofuse_ub512", "r142", NF, 512, False)]
    if "r15" in B: L += [("r15_on_ub512", "r15", ON, 512, False), ("r15_nofuse_ub512", "r15", NF, 512, False), ("r15_on_ub256", "r15", ON, 256, False), ("r15_on_ub1024", "r15", ON, 1024, False)]
    L += [("r142_on_ub256", "r142", ON, 256, False), ("up_on_ub256", "up", {}, 256, False), ("up_nofuse_ub256", "up", NF, 256, False), ("r142_on_ub1024", "r142", ON, 1024, False)]
    if full: L += [("up_on_ub512_again", "up", {}, 512, False), ("up_nocodegen_ub512", "up", NC, 512, False), ("up_nocoopmat_ub512", "up", NM, 512, False), ("up_noreorder_ub512", "up", {"GGML_VK_DISABLE_GRAPH_OPTIMIZE": "1"}, 512, False)]
    if A.short: L = [x for x in L if x[3] == 512 or x[4]]
    first = ["cpu_ub256", "r15_on_ub512", "r15_nofuse_ub512", "r142_on_ub512"]; L.sort(key=lambda x: first.index(x[0]) if x[0] in first else 9)
    for n, b, e, ub, cpu in L: run(fk, "%s_%s" % (rk, n), B[b], e, ub, ref, cpu=cpu)
if A.vkref:   # no CPU: everything against upstream b13559 on Vulkan with all fusions off; its own other micro-batch is the control
    ref = W + "/t/vk_chat.kld"; run("chat", "REF_vk_up_nofuse", B["up"], NF, 512, ref, base=True)
    subprocess.call("head -c %d %s | tail -c +21 | od -An -td4 -v -w%d > %s/chat_tokens.txt" % (20 + 4 * C * F["chat"][1], ref, 4 * C, O), shell=True)
    for n, b, e, ub in [("up_nofuse_ub256", "up", NF, 256), ("r15_on_ub512", "r15", ON, 512), ("r142_on_ub512", "r142", ON, 512), ("r15_nofuse_ub512", "r15", NF, 512), ("up_on_ub512", "up", {}, 512), ("r15_on_ub256", "r15", ON, 256), ("r142_nofuse_ub512", "r142", NF, 512)]: run("chat", "vsVK_" + n, B[b], e, ub, ref)
    os.remove(ref); end(1 if st["void"] else 0)
if A.refs:   # only the CPU references, cut to the 256 most likely tokens per position
    sp = W + "/sparse"; shutil.copy(find("sparse"), sp) if find("sparse") != sp else None; os.chmod(sp, 0o755); os.makedirs(O + "/refs", exist_ok=True)
    def refs(k, m):
        for fk in ("chat", "raw"):
            x = W + "/t/%s_%s.kld" % (k, fk); run(fk, "REF_%s_cpu" % k, B["up"], {}, 512, x, base=True, cpu=True, model=m); z = O + "/refs/%s_%s.kld" % (k, fk)
            r = subprocess.run([sp, x, z, A.cut], capture_output=True, text=True); log(k, fk, r.returncode, r.stdout.strip()); subprocess.call(["xz", "-T8", "-3", "-f", z]); os.remove(x)
            if r.returncode: st["void"].append("sparse %s %s" % (k, fk))
    th.join(); refs("q8", box["m"]); end(1 if st["void"] else 0)
for fk in ("chat", "raw"):
    ref = W + "/t/q4_%s.kld" % fk; run(fk, "REF_q4_cpu", B["up"], {}, 512, ref, base=True, cpu=True); arms(fk, "vsQ4", ref, fk == "chat")
    if fk == "chat": subprocess.call("head -c %d %s | tail -c +21 | od -An -td4 -v -w%d > %s/chat_tokens.txt" % (20 + 4 * C * F[fk][1], ref, 4 * C, O), shell=True)
    z = find("sparse")   # does cutting the reference to 256 tokens per position change the result?
    if z and "r15" in B and fk == "chat":
        q = W + "/t/cut.kld"; os.chmod(z, 0o755); log("cut", subprocess.run([z, ref, q, A.cut], capture_output=True, text=True).stdout.strip()); run(fk, "vsQ4cut_r15_on_ub512", B["r15"], ON, 512, q); run(fk, "vsQ4cut_r142_on_ub512", B["r142"], ON, 512, q); os.remove(q)
    (shutil.move(ref, "%s/q4_%s.kld" % (A.keep, fk)) if A.keep else os.remove(ref)) if os.path.exists(ref) else None
if th:
    th.join(max(60, (left() - 25) * 60))
    if box.get("m"):
        for fk in ("chat", "raw"):
            ref = W + "/t/q8_%s.kld" % fk; run(fk, "REF_q8_cpu", B["up"], {}, 512, ref, base=True, cpu=True, model=box["m"]); arms(fk, "vsQ8", ref, False); run(fk, "vsQ8_q4cpu_ub512", B["up"], {}, 512, ref, cpu=True); os.remove(ref) if os.path.exists(ref) else None
    else: st["void"].append("no Q8_0 file in time")
end(1 if st["void"] else 0)
