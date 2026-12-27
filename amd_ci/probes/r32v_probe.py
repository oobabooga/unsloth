#!/usr/bin/env python3
"""MiniMax-H3 GGUF clips with a spoken line on Vulkan. One engine build; arm A reads the prompt with --tokenizer tokenizer.json, arm B with nothing extra. Base state only; plan.json says which clips."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, threading, time, traceback, wave
from pathlib import Path
H = Path(__file__).resolve().parent / "r32v"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
PLAN = json.loads((H / "plan.json").read_text(encoding = "utf-8")); PROMPTS = json.loads((H / "prompts.json").read_text(encoding = "utf-8")); out = Path(a.out).resolve(); R = {"state": a.state, "clips": [], "sum": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, ensure_ascii = False), encoding = "utf-8")
save()
if a.state != "base": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "r32v"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "r32v"; ART.mkdir(exist_ok = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
def note(x): R["sum"].append(x); print(f"[{time.time() - T0:5.0f}s]", x, flush = True); save()
subprocess.run([sys.executable, "-m", "venv", str(W / "v")], check = True); subprocess.run([str(W / "v/bin/python"), "-m", "pip", "-q", "install", "numpy", "av"], check = True); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
import av, numpy as np
SDK = "1.4.328.1"; SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"
def run(c, limit = 1800, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = W, env = {**ENV, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = limit)
    if q.returncode: (ART / "failed.log").write_text(q.stdout[-400000:]); raise RuntimeError(f"rc {q.returncode}: {c[:200]}\n{q.stdout[-3000:]}")
    return q.stdout
def build():
    t = time.time(); S = W / "sdk/x86_64"
    run(f"curl -fsSL --retry 5 --retry-all-errors -o s.tar.xz https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz & git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q {PLAN['rev']}; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; cd ..; wait; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; python3 -m venv b; b/bin/pip install -q ninja cmake")
    e = dict(PATH = f"{W}/b/bin:{S}/bin:" + ENV["PATH"], VULKAN_SDK = str(S))
    run("cd f; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DSD_VULKAN=ON; cmake --build build --target sd-cli", **e)
    run(f"cd f; g++ -std=c++17 -O2 -mavx2 -mf16c -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Iggml/include -Ithirdparty {H}/ids.cpp -o {W}/ids -Wl,--start-group $(find build -name '*.a') -Wl,--end-group -L{S}/lib -lvulkan -lgomp -lpthread -ldl", **e)
    note(f"engine {PLAN['rev'][:8]} built in {time.time() - t:.0f} s, sd-cli {hashlib.sha256((W / 'f/build/bin/sd-cli').read_bytes()).hexdigest()[:12]}")
F = {}; FAIL = []
def fetch():
    try:
        import hubpin; base = hubpin.start(); t = time.time()
        for k, (repo, n) in [*PLAN["files"].items(), *((n, (r, n)) for r, n in PLAN["loras"])]:
            q = W / "m" / Path(n).name; q.parent.mkdir(exist_ok = True); subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(q), f"{base}/{repo}/resolve/main/{n}"], check = True, env = ENV); F[k] = q
        note(f"files: {sum(x.stat().st_size for x in F.values()) >> 20} MiB in {time.time() - t:.0f} s")
    except Exception as e: FAIL.append(repr(e))
def check_ids():
    assert hashlib.sha256(F["tokenizer"].read_bytes()).hexdigest() == PLAN["tokenizer_sha"], "another tokenizer.json"
    d = W / "p"; d.mkdir(); [(d / f"{k}.txt").write_bytes(v["text"].encode()) for k, v in PROMPTS.items()]; got = {}
    for l in run(f"{W}/ids {F['tokenizer']} {d}").splitlines():
        if l.startswith("IDS "): x = l.split(); got[x[1], x[2]] = [int(i) for i in x[3:]]
    R["ids"] = {k: {"before the change = arm A": got.get((k, "M")) == got.get((k, "A")), "arm A": got.get((k, "A")) == v["ids"]["A"], "arm B": got.get((k, "B")) == v["ids"]["B"], "tokens": [len(got.get((k, m), [])) for m in "MAB"]} for k, v in PROMPTS.items()}
    R["ids_ok"] = all(v for q in R["ids"].values() for n, v in q.items() if n != "tokens"); note("ids " + json.dumps(R["ids"]))
    if not R["ids_ok"]: R["got"] = {f"{k}_{m}": v for (k, m), v in got.items()}; raise RuntimeError("wrong token ids")
def clip(c):
    r = dict(c); R["clips"].append(r); P = PROMPTS[c["prompt"]]; w, h, n = PLAN["size"]; t = time.time(); avi = W / f"{c['name']}.avi"; log = ART / f"{c['name']}.log"
    cmd = [W / "f/build/bin/sd-cli", "--mode", "vid_gen", *(x for k in ("diffusion-model", "vae", "audio-vae", "llm") for x in ("--" + k, F[k])), *(["--tokenizer", F["tokenizer"]] if c["arm"] == "A" else []), "--lora-model-dir", W / "m", "--prompt", f"{P['text']}<lora:{Path(c['lora']).stem}:1>", "--cfg-scale", "1.0", "--width", w, "--height", h, "--rng", "cpu", "--fps", 24, "--video-frames", n, "--steps", c["steps"],
           "--sampling-method", "euler", "--scheduler", "simple", "--flow-shift", c["shift"], "--audio-flow-shift", 3, "--seed", c["seed"], "--lossless-video", "--output", avi, "--offload-to-cpu", "--max-vram", "-1", "--flash-attn", "off,diffusion=on,te=auto", "-v"]
    try:
        with open(log, "wb") as f: q = subprocess.run([str(x) for x in cmd], stdout = f, stderr = subprocess.STDOUT, env = ENV, cwd = W, timeout = 1200)
        x = log.read_text("utf-8", "replace"); r["vulkan"] = "Vulkan0" in x; r["sample_s"] = [float(v) for v in re.findall(r"sampl\w+ completed[^\n]*?([\d.]+) ?s", x)][-1:]; r["lora"] = [l[-200:] for l in x.splitlines() if "lora" in l.lower() and ("alpha" in l or "appl" in l)][:4]
        s = max((l for l in re.split(r"\n", x) if "split prompt" in l), key = len, default = ""); m = re.search(r" to (\d+) tokens (\[.*)", s); r["tokens"] = int(m[1]) if m else None; tail = m[2] if m else ""; r["marks"] = [tail.count('"<d>", '), tail.count('"</d>", ')]
        if q.returncode: raise RuntimeError(f"rc {q.returncode}: {x[-700:]}")
        k = len(P["lines"]) if c["arm"] == "B" else 0
        if r["tokens"] != len(P["ids"][c["arm"]]) or r["marks"] != [k, k]: raise RuntimeError(f"another reading: {r['tokens']} tokens, {r['marks']} marks, wanted {len(P['ids'][c['arm']])}, {k}")
        with av.open(str(avi)) as v: V = np.stack([f.to_ndarray(format = "rgb24") for f in v.decode(video = 0)])
        with av.open(str(avi)) as v:
            s = v.streams.audio[0]; ch = s.codec_context.channels; rate = s.rate; A = np.concatenate([y.reshape(-1, ch) if y.shape[0] == 1 else y.T for y in (z.to_ndarray() for z in v.decode(s))]); A = A.astype(np.float32) / (32768 if A.dtype.kind == "i" else 1)
        r.update(frames = len(V), video_std = round(float(V.std()), 1), sha = hashlib.sha256(V.tobytes() + A.tobytes()).hexdigest()[:16], sound_s = round(len(A) / rate, 2), rate = rate, rms_db = round(float(10 * np.log10(max(1e-12, (A ** 2).mean()))), 1), peak = round(float(np.abs(A).max()), 3))
        with wave.open(str(ART / f"{c['name']}.wav"), "wb") as f: f.setnchannels(ch); f.setsampwidth(2); f.setframerate(rate); f.writeframes((np.clip(A, -1, 1) * 32767).astype("<i2").tobytes())
        with av.open(str(ART / f"{c['name']}.mp4"), "w") as o:
            st = o.add_stream("libx264", rate = 24); st.width, st.height, st.pix_fmt = w, h, "yuv420p"; st.options = {"crf": "20"}
            for f in V: [o.mux(y) for y in st.encode(av.VideoFrame.from_ndarray(f, format = "rgb24"))]
            [o.mux(y) for y in st.encode()]
    except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:1200]}"
    avi.unlink(missing_ok = True); r["s"] = round(time.time() - t, 1); print(f"[{time.time() - T0:5.0f}s]", json.dumps(r, ensure_ascii = False)[:900], flush = True); save(); return r
try:
    th = threading.Thread(target = fetch); th.start(); build(); th.join()
    if FAIL: raise RuntimeError("files: " + FAIL[0])
    check_ids()
    for c in PLAN["clips"]:
        if (time.time() - T0) / 60 > PLAN["budget"]: note(f"no time from {c['name']} on"); R["cut"] = c["name"]; break
        r = clip(c)
        if "another reading" in r.get("error", ""): raise RuntimeError("wrong tokens in the engine, stopped")
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3500:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
