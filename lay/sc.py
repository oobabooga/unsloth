"""SPIR-V disk cache of the Vulkan backend on Windows: MSVC build of llama.cpp b13559 + sc.patch, its unit test, then one small model with no folder, an empty, a filled, a damaged and an unusable one."""
import glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import vks as V
W = os.path.abspath(sys.argv[1]); V.OUT = os.path.join(W, "out"); st = {"void": []}; TAG = "b13559"; COMMIT = "6a72ead8115d17ffe8d37bd32d49cd1135548f96"
def done(rc): 
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("void: %s\n\n%s\n" % (st["void"], json.dumps(st, indent=1))); print(json.dumps(st, indent=1), flush=True); sys.exit(rc)
def need(x, why):
    if not x: st["void"].append(why); done(1)
arc = os.path.join(W, "dl", "src.tar.gz"); ok, msg = V.fetch("https://codeload.github.com/ggml-org/llama.cpp/tar.gz/" + COMMIT, arc); need(ok, "source " + msg)
r = V.vk_env(W); need(r, "Vulkan SDK"); env, extra = r; S = os.path.join(W, "src"); shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
with tarfile.open(arc) as t: t.extractall(S)
S = os.path.join(S, "llama.cpp-" + COMMIT)
for c in (["init", "-q"], ["config", "core.autocrlf", "false"]): subprocess.call(["git", "-C", S] + c)
need(V.run(["git", "-C", S, "apply", os.path.join(HERE, "sc.patch")], os.path.join(V.OUT, "patch.log")) == 0, "patch")
B = os.path.join(W, "build"); need(V.run(["cmake", "-S", S, "-B", B, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF"] + extra, V.OUT + "/cmake.log", env=env) == 0, "cmake")
t = time.time(); need(V.run(["cmake", "--build", B, "--target", "test-vk-shader-cache", "llama-completion", "-j", str(os.cpu_count() or 16)], V.OUT + "/build.log", env=env) == 0, "build"); st["build_s"] = round(time.time() - t)
st["compiler"] = re.findall(r"The CXX compiler identification is (.*)", open(V.OUT + "/cmake.log", errors="replace").read())[:1]; x = open(V.OUT + "/build.log", errors="replace").read(); st["warnings"] = [l[-300:] for l in x.splitlines() if "shader-cache" in l and "warning" in l][:10]
d = os.path.join(B, "bin"); T = lambda n: V.tool(d, n)
u = [subprocess.run([T("test-vk-shader-cache")], capture_output=True, text=True, errors="replace") for _ in range(3)]; st["unit_rc"] = [p.returncode for p in u]; st["unit_out"] = (u[-1].stdout + u[-1].stderr)[-1500:]
m = os.path.join(W, "m", "small.gguf"); ok, msg = V.fetch("https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q8_0.gguf", m); need(ok, "model " + msg)
C = os.path.join(W, "spv"); shutil.rmtree(C, ignore_errors=True); os.makedirs(C); st["runs"] = []
files = lambda: glob.glob(os.path.join(C, "**", "*.spv"), recursive=True)
def go(name, folder):
    e = {**env, "GGML_VK_SHADER_CACHE_STATS": "1"}; 
    if folder: e["GGML_VK_SHADER_CACHE"] = folder
    t = time.time(); p = subprocess.run([T("llama-completion"), "-m", m, "-ngl", "99", "-no-cnv", "--temp", "0", "-n", "48", "-c", "1024", "-p", "The sea was calm when", "-lv", "4", "--no-warmup"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=e, timeout=900, stdin=subprocess.DEVNULL)
    open(V.OUT + "/run_%s.log" % name, "w", encoding="utf-8").write(p.stdout + "\n----\n" + p.stderr); q = re.findall(r"shader \d+ (compiled|read) in ([\d.]+) ms", p.stdout + p.stderr)
    row = {"run": name, "rc": p.returncode, "s": round(time.time() - t, 2), "text": hashlib.md5(p.stdout.split("The sea was calm when")[-1][:200].encode()).hexdigest()[:10], **{k: sum(a == k for a, _ in q) for k in ("compiled", "read")}, **{k + "_ms": round(sum(float(b) for a, b in q if a == k), 1) for k in ("compiled", "read")}, "files": len(files())}
    st["runs"].append(row); print(json.dumps(row), flush=True); return row
a = go("off", None); b = go("fill", C); c = go("read", C)
for i, f in enumerate(files()):
    with open(f, "r+b") as h: h.seek(os.path.getsize(f) // 2 if i % 2 else 0); h.write(b"\x5a\xa5\x5a")
dm = go("damaged", C); c2 = go("read_again", C); bad = os.path.join(W, "notadir"); open(bad, "w").close(); un = go("unusable", os.path.join(bad, "x"))
st["pass"] = bool(st["unit_rc"] == [0, 0, 0] and all(r["rc"] == 0 and r["text"] == a["text"] for r in st["runs"]) and b["compiled"] > 0 and c["compiled"] == 0 and c["read"] == b["compiled"] and dm["read"] == 0 and dm["compiled"] == b["compiled"] and c2["read"] == b["compiled"] and un["compiled"] == a["compiled"])
done(0 if st["pass"] else 1)
