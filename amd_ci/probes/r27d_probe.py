#!/usr/bin/env python3
"""stable-diffusion.cpp Winograd convolutions, cl.exe build, 16-core Zen 5, Windows: operator check, operator times, klein decode with the switch 0 / 1 / 1 / 0. CPU only, base state only."""
import argparse, hashlib, json, os, re, subprocess, sys, tarfile, time, traceback, urllib.request
from pathlib import Path
SHA = "fbc453e532199cf5792fd409b58b4d4b5fd9cb21c7744be63ed54ae286ef17c7"
H = Path(__file__).resolve().parent
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state, "sum": []}
    def save(): out.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    def say(x): rec["sum"].append(x); print(x, flush=True); save()
    if a.state != "base": rec["note"] = "all work is in the base state"; save(); return 0
    W = Path(os.environ.get("RUNNER_TEMP") or os.environ["TEMP"]) / "r27d"; W.mkdir(parents=True, exist_ok=True); art = out.parent / "r27d"; art.mkdir(exist_ok=True)
    env = dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, PYTHONUTF8="1", HF_HOME=str(W / "hf"))
    def run(c, **e): return subprocess.run([str(x) for x in c], cwd=W, env=dict(env, **e), capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        k = W / "k.tgz"; urllib.request.urlretrieve("https://github.com/danielhanchen/sd-cpp-staging/releases/download/r27d-bins/r27d_win-x64.tar.gz", k); assert hashlib.sha256(k.read_bytes()).hexdigest() == SHA, "other build"
        tarfile.open(k).extractall(W, filter="data"); B = W / "r27d_bin"; T = B / "test-winograd-conv.exe"
        for l in sorted(B.glob("ggml-cpu-*.dll")):
            for s in "10":
                r = run([T, l], GGML_CPU_CONV_WINOGRAD=s); say(f"OPTEST {l.name} switch {s} rc {r.returncode} ok {len(re.findall('^ok', r.stdout, re.M))} failed {r.stdout.count('FAIL')}")
        o = run([B / "sd-cli.exe", "-m", "none.gguf", "-p", "x", "-v"]); L = re.search(r"loaded CPU backend from (.+?\.dll)", o.stdout + o.stderr).group(1); say(f"PICKED {Path(L).name}")
        for t in (1, 4, 8, 16, 32):
            for s, mb in (("0", ""), ("1", ""), ("1", ""), ("0", "")):
                if t in (1, 4, 32) and mb: continue
                r = run([T, L, "bench", t], GGML_CPU_CONV_WINOGRAD=s, **({"WINO_MB": mb} if mb else {}))
                for x in r.stdout.splitlines(): say(f"S{s} MB{mb or '-'} {x}")
        r = run([sys.executable, "-m", "pip", "install", "-q", "pillow", "numpy", "psutil", "huggingface_hub"]); say(f"pip rc {r.returncode} {r.stderr[-200:]}")
        fetch = "import sys; sys.path.insert(0, %r); import hubpin, os; os.environ['HF_ENDPOINT'] = hubpin.start()\nfrom huggingface_hub import hf_hub_download as d\nd('unsloth/FLUX.2-klein-4B-GGUF','flux-2-klein-4b-Q4_K_M.gguf'); d('unsloth/Qwen3-4B-GGUF','Qwen3-4B-Q4_K_M.gguf'); d('unsloth/FLUX.2-dev','vae/diffusion_pytorch_model.safetensors'); d('Comfy-Org/stable-diffusion-v1-5-archive','v1-5-pruned-emaonly-fp16.safetensors'); d('comfyanonymous/ControlNet-v1-1_fp16_safetensors','control_v11p_sd15_canny_fp16.safetensors')" % str(H)
        t = time.time(); r = run([sys.executable, "-c", fetch], PYTHONIOENCODING="utf-8"); say(f"fetch rc {r.returncode} {time.time() - t:.0f} s {(r.stdout + r.stderr)[-600:] if r.returncode else ''}")
        for th, plan in ((16, ["512:1", "1024:1", "512:4"]), (8, ["512:1", "1024:1"])):
            r = run([sys.executable, "-u", H / "decode.py", B / "sd-cli.exe", art / f"t{th}", th, *plan], HF_ENDPOINT="https://huggingface.co")
            for x in r.stdout.splitlines():
                if x.startswith(("REC", "DIFF", "DONE")): say(x)
            if r.returncode: rec["error"] = (r.stdout + r.stderr)[-1500:]
        r = run([sys.executable, "-u", H / "extras.py", B / "sd-cli.exe", art / "extras", 16, art / "t16" / "512_4_m1.png"], HF_ENDPOINT="https://huggingface.co")
        for x in (r.stdout + r.stderr[-500:]).splitlines(): say(x)
    except Exception: rec["error"] = traceback.format_exc()[-2000:]
    save(); return 0
sys.exit(main())
