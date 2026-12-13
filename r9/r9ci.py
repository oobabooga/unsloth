#!/usr/bin/env python3
"""r9700b gfx1151 Vulkan pass: build P (round-10 composition + reconcile) and X (P + 16-hcup, r11-hc4, r11-q1, 14-hc320,
14-iq64) with the LunarG SDK on the runner, then test-backend-ops (switch 0/1), op perf, llama-bench arms and greedy text.
  r9ci.py --work W --budget-min M
"""
import argparse, hashlib, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT_SHA = "69db5946cd0e6c5bbdc3cd2a4dd1da4621baf1f0896694dee1a7daa9d97c6fd2"
DIFF_SHA = "6957a40143485437b531f827ffb80d7b591212aad5a591abd00b82aee3af29fb"
PARENT_TREE = "86f43574312f9cd2c9e59315d45162c9b11aaaef"
SDKVER = "1.4.363.1"
REPO, REV = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
SHARDS = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144),
          ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240)]
VK0 = {"GGML_VK_HC_UP_PAIR": "0", "GGML_VK_HC_DOWN_4W": "0", "GGML_VK_QSA_HEADS": "0", "GGML_VK_RDNA_TOPK_BALLOT": "0"}
SW = {"hcup": "GGML_VK_HC_UP_PAIR", "hc4": "GGML_VK_HC_DOWN_4W", "q1": "GGML_VK_QSA_HEADS", "vote": "GGML_VK_RDNA_TOPK_BALLOT"}
T0 = time.time()

def log(s): print("[%s] %s" % (time.strftime("%H:%M:%S"), s), flush=True)
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def run(cmd, logf, cwd=None, env=None, timeout=None):
    with open(logf, "a", errors="replace") as f:
        f.write("$ %s\n" % " ".join(cmd)); f.flush()
        try: return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env, timeout=timeout)
        except subprocess.TimeoutExpired: f.write("TIMEOUT\n"); return 124
def curl(url, dest):
    for _ in range(4):
        if subprocess.call(["curl", "-fL", "--retry", "8", "--retry-delay", "10", "-sS", "-o", dest, url]) == 0: return True
        time.sleep(10)
    return False

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--budget-min", type=float, default=100)
    a = ap.parse_args(); W = a.work; OUT = os.path.join(W, "out"); os.makedirs(OUT + "/logs", exist_ok=True)
    budget = a.budget_min * 60
    # model download in the background while building
    M = os.path.join(W, "models"); os.makedirs(M + "/UD-Q4_K_XL", exist_ok=True)
    dl = subprocess.Popen(["bash", "-c", " && ".join(
        "curl -fL --retry 8 -sS -o %s/%s https://huggingface.co/%s/resolve/%s/%s" % (M, f, REPO, REV, f) for f, _ in SHARDS)],
        stdout=open(OUT + "/dl.log", "w"), stderr=subprocess.STDOUT, env={k: v for k, v in os.environ.items() if "TOKEN" not in k})
    # sources
    for p, want in (("parent.tar.xz", PARENT_SHA), ("x.diff", DIFF_SHA)):
        h = sha256(os.path.join(HERE, p)); log("%s sha256 %s" % (p, "OK" if h == want else "MISMATCH " + h))
        if h != want: sys.exit(1)
    srcs = {}
    for arm in ("P", "X"):
        S = os.path.join(W, "src_" + arm); os.makedirs(S, exist_ok=True)
        with tarfile.open(os.path.join(HERE, "parent.tar.xz")) as tf: tf.extractall(S)
        for c in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A", "-f"]):
            subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t = subprocess.run(["git", "-C", S, "write-tree"], capture_output=True, text=True).stdout.strip()
        log("%s parent tree %s %s" % (arm, t, "OK" if t == PARENT_TREE else "MISMATCH")); 
        if t != PARENT_TREE: sys.exit(1)
        if arm == "X":
            rc = subprocess.call(["git", "-C", S, "apply", os.path.join(HERE, "x.diff")]); log("X apply rc=%d" % rc)
            if rc: sys.exit(1)
        shutil.rmtree(os.path.join(S, ".git"), ignore_errors=True); srcs[arm] = S
    # Vulkan SDK
    V = os.path.join(W, "vksdk"); X = os.path.join(V, "x86_64")
    if not os.path.exists(os.path.join(X, "bin", "glslc")):
        os.makedirs(V, exist_ok=True)
        curl("https://sdk.lunarg.com/sdk/download/%s/linux/vulkansdk-linux-x86_64-%s.tar.xz" % (SDKVER, SDKVER), W + "/vksdk.tar.xz")
        subprocess.call(["tar", "xJf", W + "/vksdk.tar.xz", "-C", V, "--strip-components=1"])
    env = dict(os.environ); env["VULKAN_SDK"] = X; env["PATH"] = X + "/bin:" + env["PATH"]
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DGGML_OPENMP=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DGGML_VULKAN=ON",
             "-DVulkan_LIBRARY=" + X + "/lib/VulkanLoader/lib/libvulkan.so", "-DVulkan_INCLUDE_DIR=" + X + "/include",
             "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    bins = {}
    for arm in ("X", "P"):
        B = os.path.join(W, "build_" + arm); t = time.time()
        if run(["cmake", "-S", srcs[arm], "-B", B] + flags, OUT + "/cmake_%s.log" % arm, env=env) or \
           run(["cmake", "--build", B, "--target", "llama-bench", "llama-completion", "test-backend-ops", "-j", str(os.cpu_count() or 16)],
               OUT + "/build_%s.log" % arm, env=env):
            log("FATAL build %s" % arm); sys.exit(1)
        bins[arm] = B + "/bin"; log("built %s in %.0f s" % (arm, time.time() - t))
    res = []
    def go(id_, arm, tool, env_, args, timeout=1800):
        e = dict(os.environ); e.update(env_); e["GGML_VK_VISIBLE_DEVICES"] = "0"
        e = {k: v for k, v in e.items() if "TOKEN" not in k}
        lp = OUT + "/logs/%s.log" % id_; t = time.time()
        with open(lp, "w") as f:
            f.write(json.dumps({"env": env_, "args": args}) + "\n"); f.flush()
            try:
                p = subprocess.run([bins[arm] + "/" + tool] + args, stdout=subprocess.PIPE, stderr=f, env=e, timeout=timeout); rc = p.returncode; so = p.stdout.decode(errors="replace")
            except subprocess.TimeoutExpired: rc, so = -9, ""
        r = {"id": id_, "arm": arm, "env": env_, "rc": rc, "secs": round(time.time() - t, 1), "stdout": so[-30000:],
             "engaged": [l.strip() for l in open(lp, errors="replace") if "ggml_vulkan: hc_" in l or "lightning_indexer_q1" in l or "ballot histogram" in l]}
        res.append(r); open(OUT + "/results.jsonl", "a").write(json.dumps(r) + "\n"); log("%s rc=%d %.0fs %s" % (id_, rc, r["secs"], r["engaged"][:1]))
        return r
    on = lambda k: {**VK0, SW[k]: "1"}
    # device info
    go("devices", "X", "llama-bench", {}, ["--list-devices"])
    for v in ("0", "1"):
        go("ops.vote_%s" % v, "X", "test-backend-ops", on("vote") if v == "1" else VK0, ["test", "-b", "Vulkan0", "-o", "TOP_K"])
        go("ops.q1_%s" % v, "X", "test-backend-ops", on("q1") if v == "1" else VK0, ["test", "-b", "Vulkan0", "-o", "LIGHTNING_INDEXER", "-p", "hsk=128,nh=4,"])
    rc = dl.wait(); log("model download rc=%d" % rc)
    MP = os.path.join(M, SHARDS[0][0])
    if rc or any(os.path.getsize(os.path.join(M, f)) != s_ for f, s_ in SHARDS):
        log("FATAL model download"); sys.exit(1)
    BA = ["-m", MP, "-dev", "Vulkan0", "-ngl", "99", "-fa", "1", "-lzm", "off", "-lm", "mmap", "-o", "jsonl"]
    # engagement inside the model (verbose, short), then timed long-context decode without -v
    for a_, e_ in (("q1", on("q1")), ("vote", on("vote"))):
        go("eng.%s" % a_, "X", "llama-bench", e_, BA + ["-b", "2048", "-ub", "2048", "-p", "0", "-n", "8", "-d", "16384", "-r", "1", "-v"])
    arms = [("P", "P", {}), ("off", "X", VK0), ("vote", "X", on("vote")), ("PA", "P", {}), ("q1", "X", on("q1"))]
    for r in range(4):
        if time.time() - T0 > budget * 0.8: log("budget: stop depth rounds at %d" % r); break
        order = arms[r % 5:] + arms[:r % 5]
        for a_, b_, e_ in (order if r % 2 == 0 else order[::-1]):
            go("dl.%s.r%d" % (a_, r), b_, "llama-bench", e_, BA + ["-b", "2048", "-ub", "2048", "-p", "0", "-n", "64", "-d", "16384,32768", "-r", "1"])
    CMP = ["-m", MP, "-dev", "Vulkan0", "-ngl", "99", "-f", HERE + "/prompt_long.txt", "-n", "128", "-c", "20480", "-b", "2048", "-ub", "2048",
           "--temp", "0", "--top-k", "1", "--seed", "1", "-no-cnv", "--no-display-prompt", "-fa", "on", "--no-warmup", "-v"]
    for a_, b_, e_ in (("P", "P", {}), ("off", "X", VK0), ("q1", "X", on("q1")), ("vote", "X", on("vote"))):
        go("text.%s" % a_, b_, "llama-completion", e_, CMP)
    log("=== DONE %.0f min" % ((time.time() - T0) / 60))

if __name__ == "__main__":
    main()
