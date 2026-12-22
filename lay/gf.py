"""llama.cpp b13559 (public) + lay/pin.patch on gfx1151: a HIP graph that counts as out of memory must not end the server, and the text stays the same."""
import hashlib, json, os, re, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = W + "/out"; os.makedirs(O, exist_ok=True)
SHA = "6a72ead8115d17ffe8d37bd32d49cd1135548f96"; M = ("50968a4468ef4233ed78cd7c3de230dd1d61a56b", "Qwen3-0.6B-Q4_K_M.gguf", "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")
def sh(c, log, **k): r = subprocess.run(c, stdout=open(O + "/" + log, "a"), stderr=subprocess.STDOUT, **k).returncode; print(" ".join(c)[:110], "rc", r, flush=True); return r
def get(u, p, oid=None):
    urllib.request.urlretrieve(u, p)
    assert oid is None or hashlib.sha256(open(p, "rb").read()).hexdigest() == oid, "wrong sha256 " + p
get("https://codeload.github.com/ggml-org/llama.cpp/tar.gz/" + SHA, W + "/src.tgz"); tarfile.open(W + "/src.tgz").extractall(W, filter="data"); S = W + "/llama.cpp-" + SHA
assert sh(["patch", "-p1", "-i", H + "/pin.patch"], "patch.log", cwd=S) == 0
C = "/opt/rocm/lib/llvm/bin/clang"; B = W + "/b"
assert sh(["cmake", "-S", S, "-B", B, "-DCMAKE_BUILD_TYPE=Release", "-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DCMAKE_PREFIX_PATH=/opt/rocm", "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF"], "cmake.log") == 0
assert sh(["cmake", "--build", B, "--target", "llama-server", "-j", str(os.cpu_count() or 16)], "build.log") == 0
get("https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/%s/%s" % M[:2], W + "/m.gguf", M[2])
wiki = open(H + "/wiki.test.raw", encoding="utf-8").read(); P = [("a%d" % i, wiki[90000*i + 5000:90000*i + 5000 + n], g) for i, (n, g) in enumerate([(200, 200), (12000, 200), (900, 300), (30000, 120), (200, 200), (4000, 300)])]
def post(b): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18471/completion", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=600))
def arm(name, env):
    lf = O + "/srv_%s.log" % name; e = {**os.environ, **env}; f = open(lf, "w"); r = {"arm": name, "items": {}}
    p = subprocess.Popen([B + "/bin/llama-server", "-m", W + "/m.gguf", "-ngl", "99", "-c", "16384", "-np", "1", "--port", "18471", "-lv", "4"], env=e, stdout=f, stderr=subprocess.STDOUT)
    try:
        for _ in range(240):
            try: urllib.request.urlopen("http://127.0.0.1:18471/health", timeout=2); break
            except Exception: time.sleep(0.5)
        t = time.time(); n = 0
        for k, x, g in P:
            q = post({"prompt": x, "n_predict": g, "temperature": 0, "top_k": 1, "ignore_eos": True, "cache_prompt": False, "n_probs": 5}); n += g
            r["items"][k] = hashlib.md5(json.dumps([q["content"], q.get("completion_probabilities")], sort_keys=True).encode()).hexdigest()[:10]
        r["secs"] = round(time.time() - t, 1)
    except Exception as x: r["error"] = repr(x)[:120]
    r["died"] = p.poll() is not None; p.terminate(); p.wait(60); f.close(); l = open(lf, errors="replace").read()
    r["fallbacks"] = [re.sub(r"\s+", " ", y)[-170:] for y in l.splitlines() if "no memory left for a CUDA graph" in y]; print(json.dumps(r), flush=True); return r
T = "GGML_CUDA_GRAPH_FALLBACK_TEST"
R = [arm(*a) for a in (("graphs_off", {"GGML_CUDA_DISABLE_GRAPHS": "1"}), ("default", {}), ("every", {T: "1"}), ("second", {T: "2"}), ("third", {T: "3"}), ("seventh", {T: "7"}), ("switch_off", {"GGML_CUDA_GRAPH_FALLBACK": "0", T: "1"}), ("small_chunks_5th", {T: "5", "GGML_CUDA_GRAPH_CHUNK_SIZE": "64"}), ("default2", {}))]
ref = R[0]["items"]; bad = [r["arm"] for r in R if r["died"] or r.get("error") or r["items"] != ref]
for a in ("every", "second", "third", "seventh", "small_chunks_5th"):
    if not next(r for r in R if r["arm"] == a)["fallbacks"]: bad.append(a + ": fallback did not run")
for a in ("graphs_off", "default", "switch_off", "default2"):
    if next(r for r in R if r["arm"] == a)["fallbacks"]: bad.append(a + ": unexpected fallback")
json.dump(R, open(O + "/gf.json", "w"), indent=1); print("RESULT bad:", bad, flush=True); sys.exit(bool(bad))
