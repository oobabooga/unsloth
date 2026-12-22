"""Compute buffer of Muse + DFlash2 with and without ngram-mod chained first, per context (server start only).

Weights are never read for content: header by HTTP range, the rest a sparse file."""
import glob, json, os, re, signal, subprocess, sys, tarfile, time, urllib.request
work, flavor = sys.argv[1:3]; ENG = sys.argv[3] if len(sys.argv) > 3 else None
TAG = "b13171-mix-036ab38"; REV = "3fd47b689ebdc2e160b537717cae869a85e1811a"
HF = f"https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/{REV}/"
FILES = {"Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf": 15686273120, "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf": 1883987232}
os.makedirs(work, exist_ok=True); os.makedirs("out", exist_ok=True)
for f, size in FILES.items():
    p = f"{work}/{f}"
    if not os.path.exists(p):
        r = urllib.request.Request(HF + f, headers={"Range": "bytes=0-134217727", "User-Agent": "size-probe/1.0"})
        open(p, "wb").write(urllib.request.urlopen(r, timeout=600).read()); os.truncate(p, size)
eng = ENG or f"{work}/eng_{flavor}"
if not os.path.isdir(eng):
    t = f"{work}/{flavor}.tgz"
    urllib.request.urlretrieve(f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-{flavor}.tar.gz", t)
    os.makedirs(eng); tarfile.open(t).extractall(eng, filter="data")
S = glob.glob(eng + "/**/llama-server", recursive=True)[0]
libs = ":".join(sorted({os.path.dirname(p) for p in glob.glob(eng + "/**/*.so*", recursive=True)}) + [os.environ.get("LD_LIBRARY_PATH", "")])
env = {**os.environ, "LD_LIBRARY_PATH": libs}
print(subprocess.run([S, "--list-devices"], env=env, capture_output=True, text=True).stdout, flush=True)
M, D = (f"{work}/{f}" for f in FILES)
NG = "--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64".split()
CTX = [int(x) for x in os.environ["CTXS"].split(",")] if os.environ.get("CTXS") else [571904, 131072, 163840, 180224, 189952, 195072, 196608, 198144, 199168, 200192, 205824, 211200, 221440, 227072, 232192,
       245760, 262144, 327680, 393216, 458752, 524288, 552960, 568576, 587776, 622592]
rows = []
for c in CTX:
    r = {"ctx": c}
    for arm in ("D", "C"):
        spec = ["--spec-type", "draft-dflash" if arm == "D" else "ngram-mod,draft-dflash", "--spec-draft-n-max", "7"] + (NG if arm == "C" else [])
        cmd = [S, "-m", M, "--model-draft", D, "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", str(c), "-ngl", "-1", "--fit", "off",
               "--kv-unified", "--jinja", "--verbosity", "4", "--spec-draft-n-ubatch", "68", "--ctx-checkpoints", "10", "--load-mode", "none",
               "--no-warmup", "--host", "127.0.0.1", "--port", "18777"] + spec
        lf = f"out/{flavor}_{arm}_{c}.log"; t0 = time.time()
        p = subprocess.Popen(cmd, env=env, stdout=open(lf, "w"), stderr=subprocess.STDOUT, start_new_session=True)
        while time.time() - t0 < 240 and p.poll() is None:
            txt = open(lf, errors="replace").read()
            if "server is listening" in txt or "model loaded" in txt or "prompt cache is" in txt: break
            time.sleep(0.5)
        time.sleep(1); os.killpg(p.pid, signal.SIGKILL) if p.poll() is None else None; p.wait()
        txt = open(lf, errors="replace").read()
        r[arm] = [float(x) for x in re.findall(r"sched_reserve:\s+(?:ROCm|Vulkan|CUDA)\d+ compute buffer size =\s+([\d.]+) MiB", txt)]
        if not r[arm]: r[arm + "_err"] = txt[-600:]
    r["chain_cost"] = round(max(r["C"]) - max(r["D"]), 2) if r["C"] and r["D"] else None
    rows.append(r); print(json.dumps(r), flush=True); json.dump(rows, open(f"out/sizes_{flavor}.json", "w"), indent=0)
print("SIZES_DONE", flavor)
