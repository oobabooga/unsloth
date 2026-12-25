"""pics_all.py WORK --tags T1,T2 --asset SUFFIX --models q35,g4e,g4,q4,ink [--local DIR=NAME ...] : the picture gate (pics.py) with packages of unslothai/llama.cpp and public models.
SUFFIX: linux-x64-cuda13-newer.tar.gz, linux-x64-vulkan.tar.gz, linux-x64-rocm-gfx1151.tar.gz, bin-macos-arm64.tar.gz, windows-x64-cuda13-newer.zip ... --local: an unpacked package that is not public yet.
Needs huggingface_hub; for CUDA the CUDA 13 runtime and cuBLAS on the library path (--cuda-pip fetches them from pip). Results: WORK/pics_*; the last line of each run is VERDICT PICS NAME ALL."""
import argparse, glob, os, platform, subprocess, sys, tarfile, urllib.request, zipfile
sys.stdout.reconfigure(encoding="utf-8", errors="replace"); H = os.path.dirname(os.path.abspath(__file__)); a = argparse.ArgumentParser(); a.add_argument("work"); a.add_argument("--tags", default=""); a.add_argument("--asset", default=""); a.add_argument("--models", default="q35"); a.add_argument("--local", action="append", default=[]); a.add_argument("--cuda-pip", action="store_true"); a.add_argument("--extra", default=""); a = a.parse_args()
W = os.path.abspath(a.work); os.makedirs(W + "/m", exist_ok=True)
M = {"q36": ("unsloth/Qwen3.6-35B-A3B-GGUF", ["Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf"], ["--cpu-moe"]), "q35": ("unsloth/Qwen3.5-4B-GGUF", ["Qwen3.5-4B-UD-Q4_K_XL.gguf"], []), "g4e": ("unsloth/gemma-4-E4B-it-GGUF", ["gemma-4-E4B-it-UD-Q4_K_XL.gguf"], []), "g4": ("unsloth/gemma-4-26B-A4B-it-GGUF", ["gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"], []),
     "g4s": ("unsloth/gemma-4-26B-A4B-it-GGUF", ["gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf"], []), "ink": ("unsloth/Inkling-2-Mini-GGUF", ["Inkling-2-Mini-UD-Q2_K_XL.gguf"], []),
     "q4": ("unsloth/Qwen4-35B-A3B-GGUF", ["UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf" % i for i in (1, 2)], ["--cpu-moe"]), "q4s": ("unsloth/Qwen4-35B-A3B-GGUF", ["UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-0000%d-of-00002.gguf" % i for i in (1, 2)], ["--cpu-moe"])}
if a.cuda_pip:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", W + "/py", "nvidia-cublas==13.*", "nvidia-cuda-runtime==13.*"], check=True); win = os.name == "nt"
    L = sorted({os.path.dirname(f) for p in (("cudart64_13*.dll", "cublas64_13*.dll") if win else ("libcudart.so.13*", "libcublas.so.13*")) for f in glob.glob(W + "/py/**/" + p, recursive=True)}); assert L, "no CUDA 13 runtime in " + W + "/py"
    v = "PATH" if win else "LD_LIBRARY_PATH"; os.environ[v] = os.pathsep.join(L + [os.environ.get(v, "")])
B = [tuple(x.split("=", 1)) for x in a.local]
for t in filter(None, a.tags.split(",")):
    d = "%s/%s" % (W, t)
    if not os.path.isdir(d):
        n = ("llama-%s-%s" if a.asset.startswith("bin-") else "app-%s-%s") % (t, a.asset); f = W + "/" + n; urllib.request.urlretrieve("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (t, n), f); os.makedirs(d)
        zipfile.ZipFile(f).extractall(d) if f.endswith(".zip") else tarfile.open(f).extractall(d); os.remove(f)
    B.append((d, t))
from huggingface_hub import hf_hub_download as dl
res = []
for m in a.models.split(","):
    repo, files, more = M[m]; P = [dl(repo, f, local_dir=W + "/m/" + m) for f in [*files, "mmproj-F16.gguf"]]
    for d, name in B:
        x = "llama-server" + (".exe" if platform.system() == "Windows" else ""); b = os.path.dirname(glob.glob(d + "/**/" + x, recursive=True)[0]); o = subprocess.run([b + "/" + x, "--list-devices"], capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=b + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""))); print(name, (o.stdout + o.stderr).strip()[-200:], flush=True)
        r = subprocess.run([sys.executable, "-u", H + "/pics.py", m + "_" + name, b, P[0], P[-1], W, *more, *a.extra.split()], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONUTF8="1")); print(r.stdout, flush=True); res.append((m, name, ([l for l in r.stdout.splitlines() if l.startswith("VERDICT")] or ["NO VERDICT"])[-1]))
print("==== PICTURE GATE"); [print("%-4s %-26s %s" % x) for x in res]
sys.exit(0 if res and all(x[2].endswith(" ALL PASS") for x in res) else 1)   # 1 also when an old package shows its known fault
