import json, os, re, subprocess, sys, time, collections
from huggingface_hub import hf_hub_download
W = os.environ["DEGIMA_WORKDIR"]
Q = os.environ.get("I_QUANT", "UD-IQ1_S")
RELS = os.environ.get("I_RELS", "b13683-mix-249bb36,b13171-mix-036ab38").split(",")
sh = lambda c: subprocess.run(c, shell=True, check=True)
os.makedirs("out", exist_ok=True)
sh("nproc; free -g; g++ --version | head -1; ldd --version | head -1")
fs = [hf_hub_download("unsloth/Qwen4-35B-A3B-GGUF", f"{Q}/Qwen4-35B-A3B-{Q}-0000{i}-of-00002.gguf", local_dir=W + "/m") for i in (1, 2)]
def rel(tag):
    d = f"{W}/b/{tag}"; os.makedirs(d, exist_ok=True)
    sh(f"curl -sSfL https://github.com/unslothai/llama.cpp/releases/download/{tag}/app-{tag}-linux-x64-rocm-gfx1151.tar.gz | tar xz -C {d}")
    return d
import device_multiplier, pathlib
B = {t: rel(t) for t in RELS}
def patched(tag):
    d = f"{W}/b/{tag}-fix"; s = W + "/src"; os.makedirs(s, exist_ok=True)
    patch = os.path.abspath("fix.patch")
    sh(f"cp -r {B[tag]} {d}; curl -sSfL https://github.com/unslothai/llama.cpp/releases/download/{tag}/llama.cpp-source-{tag}.tar.gz | tar xz --strip-components=1 -C {s}")
    sh(f"cd {s} && patch -p1 < {patch} && (cmake -S . -B b -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF && cmake --build b -j4 --target ggml-base) 2>&1 | tail -5")
    sh(f"for f in {d}/libggml-base.so.1*; do cp -L {s}/b/bin/libggml-base.so.1 $f; done; ls -la {d}/libggml-base*")
    B["fix"] = d
PAIR = {"GGML_CUDA_DISABLE_SHEXP_STREAM": "1", "GGML_CUDA_DISABLE_GDN_CONV_FUSION": "1"}
GEN = ["-pg", "8192,1", "-pg", "512,128", "-p", "0", "-n", "0"]
PP = ["-p", "8192", "-n", "0"]
def run(name, tag, env, args, reps=2, gpus="0,1", trace=False):
    e = dict(os.environ, LD_LIBRARY_PATH=B[tag], HIP_VISIBLE_DEVICES="0", **env)
    if trace: e["GGML_ALLOC_PLANS_TRACE"] = "1"
    c = [B[tag] + "/llama-bench", "-m", fs[0], "-ngl", "99", "-fa", "1", "-r", str(reps), "-o", "jsonl"] + (["-v"] if trace else []) + args
    t = time.time()
    p = subprocess.run(c, env=e, capture_output=True, text=True, timeout=1500)
    r = []
    for l in p.stdout.splitlines():
        if l.startswith("{"):
            j = json.loads(l); r.append((f"pp{j['n_prompt']}+tg{j['n_gen']}", [round(x, 1) for x in j["samples_ts"]]))
    print(f"RUN {name} | {tag} | gpus {gpus} | {r} | rc {p.returncode} {time.time()-t:.0f}s", flush=True)
    if p.returncode: print(p.stderr[-3000:], flush=True)
    if trace:
        open(f"out/{name}.log", "w").write(p.stderr)
        L = [l for l in p.stderr.splitlines() if "ggml_gallocr" in l or "pipeline para" in l]
        made = [float(m.group(1)) for l in L if (m := re.search(r"plan made: \d+ nodes, ([\d.]+) ms", l))]
        print(f"TRACE {name}: plans made {len(made)}, {sum(made):.0f} ms", flush=True)
        for k, v in collections.Counter(re.sub(r"\(\d+\)", "", re.sub(r"[\d.]+ ms", "", l)) for l in L).most_common(25): print("   ", v, k[:170], flush=True)
    return r
def text(name, tag, env):
    e = dict(os.environ, LD_LIBRARY_PATH=B[tag], HIP_VISIBLE_DEVICES="0", **env)
    p = subprocess.run([B[tag] + "/llama-completion", "-m", fs[0], "-ngl", "99", "-fa", "on", "-c", "8192", "-n", "96", "--temp", "0", "-s", "1", "-no-cnv", "-f", W + "/prompt.txt"],
                       env=e, capture_output=True, text=True, timeout=1500, stdin=subprocess.DEVNULL)
    import hashlib
    print(f"TEXT {name} rc {p.returncode} sha {hashlib.sha256(p.stdout.encode()).hexdigest()[:12]} len {len(p.stdout)} | {p.stdout[-200:]!r}", flush=True)
    if p.returncode: print(p.stderr[-2000:], flush=True)
if __name__ == "__main__":
    N, O = RELS[0], RELS[-1]
    patched(N)
    OFF = {"GGML_ALLOC_KEEP_RESERVED": "0"}
    so = device_multiplier.build(pathlib.Path(W) / "shim")
    import glob
    hip = (sorted(glob.glob(B[N] + "/**/libamdhip64.so.*", recursive=True)) or [""])[0]
    print("hip", hip, flush=True)
    TWO = {"LD_PRELOAD": f"{so}:{hip}", "SHIM_EXTRA_DEVICES": "1", "AMD_CI_SPOOFED_DEVICES": "1"}
    run("trace_release_1gpu", N, {}, GEN, 1, trace=True)
    run("trace_fix_1gpu", "fix", {}, GEN, 1, trace=True)
    run("trace_release_2dev", N, TWO, GEN, 1, trace=True)
    run("trace_fix_2dev", "fix", TWO, GEN, 1, trace=True)
    for a, tag, env in [("release", N, {}), ("fix", "fix", {}), ("kill", "fix", OFF), ("pair", N, PAIR)] + [("pair", N, PAIR), ("kill", "fix", OFF), ("fix", "fix", {}), ("release", N, {})]:
        run(a + "_1gpu", tag, env, GEN)
    for a, tag, env in [("release", N, {}), ("fix", "fix", {}), ("fix", "fix", {}), ("release", N, {})]:
        run(a + "_2dev", tag, dict(env, **TWO), GEN)
    open(W + "/prompt.txt", "w").write("".join(f"Line {i}: the value of item {i} is {i*i % 97}.\n" for i in range(260)) + "Summary of the list above:")
    text("release", N, {}); text("fix", "fix", {}); text("release", N, {}); text("kill", "fix", OFF)
    for a in ["none", "pair"]: run("old_1gpu_" + a, O, PAIR if a == "pair" else {}, GEN)
