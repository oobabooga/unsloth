"""Zen 5 on Windows, cl.exe build: Q4_K tiled against repacked, operator and whole klein renders. Runs once (base state)."""
import argparse, hashlib, json, os, re, subprocess, time, urllib.request, zipfile
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("--state"); a.add_argument("--tree"); a.add_argument("--out"); a, _ = a.parse_known_args()
out = Path(a.out); rec = {}
def save(): out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
if a.state and a.state != "base": rec["skipped"] = "measured in base"; save(); raise SystemExit
W = Path(os.environ.get("AMD_CI_WORK") or os.environ["RUNNER_TEMP"]) / "win5"; W.mkdir(parents=True, exist_ok=True)
try:
    z = W / "winbin.zip"; urllib.request.urlretrieve("https://github.com/danielhanchen/sd-cpp-staging/releases/download/win5-test/winbin.zip", z); zipfile.ZipFile(z).extractall(W); B = W / "winbin"
    rec["cpu"] = subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor | select Name,NumberOfCores,Caption | ConvertTo-Json)"], capture_output=True, text=True, errors="replace").stdout
    R, T = {"GGML_CPU_TILED_OVER_REPACK": "0"}, {"GGML_CPU_TILED_OVER_REPACK": "1"}; ARM = {"repack": R, "tiled": T, "default": {}}; TH = str(max(1, os.cpu_count() // 2)); rec["threads"] = TH
    def run(exe, args, env, to=1800):
        e = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; e.pop("GGML_CPU_TILED_OVER_REPACK", None); e.update(MMB_NOREF="1", **env)
        p = subprocess.run([str(B / exe), *args], capture_output=True, text=True, errors="replace", cwd=B, env=e, timeout=to); return p.returncode, p.stdout + p.stderr
    rec["pick"] = {k: [re.findall(r"ggml-cpu-(\w+)", t)[:1], re.findall(r"START (\w+) (\w+)", t)] for k, e in ARM.items() for t in [run("start.exe", [], e)[1]]}; print(rec["cpu"], rec["pick"], flush=True); save()
    rec["ops"] = []
    for ty in ("q4_K", "q2_K"):
        for K, N, M in ((3072, 3072, 1100), (3072, 9216, 1100)):
            row = {"type": ty, "N": N, **{k: [] for k in ARM}, "bits": {}}
            for r in range(6):
                for k in (list(ARM) if r % 2 == 0 else list(ARM)[::-1]):
                    t = run("mmbench.exe", [TH, "5", ty, str(K), str(N), str(M)], ARM[k])[1]; m = re.search(r"best ([0-9.]+) s", t)
                    if not m: raise RuntimeError(t[-800:])
                    row[k].append(float(m[1])); row["bits"][k] = re.search(r"bits (\w+)", t)[1]
            rec["ops"].append(row); print(ty, N, {k: min(row[k]) for k in ARM}, row["bits"], flush=True); save()
    def get(r, n):
        p = W / n.replace("/", "_")
        if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/{r}/resolve/main/{n}", p)
        return str(p)
    dit = {"Q4_K_M": get("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf")}; te, vae = get("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), get("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")
    rec["renders"] = []
    def render(k, tag, steps=4):
        o = W / "x.png"; o.unlink(missing_ok=True); t0 = time.time()
        rc, y = run("sd-cli.exe", ["--diffusion-model", dit["Q4_K_M"], "--llm", te, "--vae", vae, "--cfg-scale", "1", "--steps", str(steps), "--sampling-method", "euler", "--flow-shift", "16", "-W", "512", "-H", "512", "-s", "42", "--rng", "cpu", "--mmap", "--threads", TH, "-p", "a red fox sitting in fresh snow at dawn, detailed fur", "-o", str(o), "-v"], ARM[k]); w = time.time() - t0
        def q(p): v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for m in re.finditer(p, y)]; return round(sum(v), 2) if v else None
        z = {"arm": k, "tag": tag, "rc": rc, "wall": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)"), "te": q(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)"), "vae": q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)"), "lib": re.findall(r"ggml-cpu-\w+", y)[:1], "png": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-600:]}
        if tag != "warm": rec["renders"].append(z)
        print(json.dumps(z), flush=True); save()
    render("repack", "warm", 1)
    for i, k in enumerate(["repack", "tiled", "tiled", "repack"] * 3): render(k, i)
    render("default", 99)
except Exception as e: rec["error"] = repr(e)[-1500:]
save()
