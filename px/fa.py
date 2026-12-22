"""Attention precision in a published build's picture encoder: GPU nodes against double precision, whole encoder against CPU and transformers F32."""
import glob, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request
import numpy as np
T0 = time.time(); H = os.path.dirname(os.path.abspath(__file__)); TAG = "b13171-mix-036ab38"; O = []; sys.path.insert(0, H)
def log(*a): print(f"[{time.time() - T0:7.1f}]", *a, flush=True)
def res(**k): O.append(k); json.dump(O, open("fa.json", "w"), indent=0); log("RESULT", json.dumps(k))
from page import page; from huggingface_hub import hf_hub_download
W = os.environ["PX_TMP"] + "/w"; os.makedirs(W + "/eng", exist_ok=True); U = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/"
urllib.request.urlretrieve(U + f"app-{TAG}-linux-x64-rocm-gfx1151.tar.gz", W + "/e.tgz"); tarfile.open(W + "/e.tgz").extractall(W + "/eng", filter="data"); urllib.request.urlretrieve(U + f"llama.cpp-source-{TAG}.tar.gz", W + "/s.tgz"); tarfile.open(W + "/s.tgz").extractall(W + "/s", filter="data")
E = os.path.dirname(glob.glob(W + "/eng/**/llama-server", recursive=True)[0]); s = os.path.dirname(glob.glob(W + "/s/*/CMakeLists.txt")[0]); DIRS = sorted({os.path.dirname(x) for x in glob.glob(W + "/eng/**/*.so*", recursive=True)}); LDP = ":".join([E] + DIRS)
L = lambda n: next(x for x in (E + "/" + n + ".so.1", E + "/" + n + ".so") if os.path.exists(x))
c = f"g++ -O3 -march=native -std=c++17 -w -I{s}/ggml/include -I{s}/include -I{s}/tools/mtmd {H}/faprobe.cpp -o {W}/faprobe {L('libmtmd')} {L('libllama')} {L('libggml')} {L('libggml-base')} -lpthread -Wl,--allow-shlib-undefined"
r = subprocess.run(c, shell=True, capture_output=True, text=True); log("compile", r.returncode, r.stderr[-800:]); assert r.returncode == 0
R = "unsloth/Muse-Glimmer-1.5-30B-GGUF"; MM = hf_hub_download(R, "mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", local_dir=W + "/m"); TX = hf_hub_download(R, "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf", local_dir=W + "/m"); log("files ready")
NT = str(min(16, os.cpu_count() or 8)); N = int(os.environ.get("PX_N", "896")); open(W + "/p.rgb", "wb").write(page(N, N).tobytes())
def probe(dev, arms, tag, extra={}):
    q = subprocess.run([W + "/faprobe", TX, MM, W + "/p.rgb", str(N), str(N), W + "/" + tag, dev, arms], env={**os.environ, "LD_LIBRARY_PATH": LDP, "FA_LIBS": E, "FA_THREADS": NT, "FA_EMBD": "6656", **extra}, capture_output=True, text=True); t = q.stdout + q.stderr
    open(f"probe_{tag}.log", "w").write(t[-400000:]); log(tag, "rc", q.returncode); print("\n".join(l for l in t.splitlines() if re.match(r"device|OP |ARM|PROBE|no dev|unexp|bad", l)), flush=True)
    if q.returncode: log(t[-1500:])
d = subprocess.run([W + "/faprobe", TX, MM, W + "/p.rgb", str(N), str(N), W + "/x", "?", "x"], env={**os.environ, "LD_LIBRARY_PATH": LDP, "FA_LIBS": E}, capture_output=True, text=True).stdout; log(d); G = next(x for x in re.findall(r"device (\S+)", d) if x != "CPU")
probe(G, "plain,none,ops,win,win_mask,cpu_op,exact,exact_all,noise1e-3,noise1e-5,noise1e-7,nofa", "gpu"); probe("CPU", "plain,exact,noise1e-7,noise1e-5", "cpu")
A = {os.path.basename(p)[:-4]: np.fromfile(p, np.float32).reshape(-1, 6656) for p in glob.glob(W + "/gpu_*.bin") + glob.glob(W + "/cpu_*.bin")}
def cmp(a, b):
    na = a / np.sqrt((a ** 2).mean(-1, keepdims=True) + 1e-12); nb = b / np.sqrt((b ** 2).mean(-1, keepdims=True) + 1e-12); k = (na * nb).mean(-1)
    return dict(equal=bool(np.array_equal(a, b)), rel_rms=round(float(np.sqrt(((na - nb) ** 2).mean(-1)).mean()), 5), cos_min=round(float(k.min()), 4))
for a, b in [("gpu_plain", x) for x in A if x != "gpu_plain"] + [("cpu_plain", x) for x in A if x not in ("cpu_plain", "gpu_plain")] + [("gpu_exact", "gpu_win"), ("gpu_exact_all", "gpu_win"), ("gpu_exact_all", "gpu_keep")]:
    if a in A and b in A: res(kind="cmp", a=a, b=b, **cmp(A[a], A[b]))
# publisher's model on the CPU, position table with border padding as in the C++ code
import torch; torch.set_num_threads(int(NT)); from safetensors import safe_open; from transformers import AutoConfig; from transformers.models.muse_glimmer import modeling_muse_glimmer as M
RR = "meta-models/Muse-Glimmer-1.5-30B"; vc = AutoConfig.from_pretrained(RR).vision_config; vc._attn_implementation = "sdpa"; idx = json.load(open(hf_hub_download(RR, "model.safetensors.index.json")))["weight_map"]; sh = sorted({v for k, v in idx.items() if "vision" in k}); log("shards", sh)
@torch.no_grad()
def ref(dt):
    with torch.device("meta"): t = M.MuseGlimmerVisionModel._from_config(vc)
    sd, ad = {}, {}
    for f in sh:
        with safe_open(hf_hub_download(RR, f, local_dir=W + "/r"), "pt") as z:
            for k in z.keys():
                if k.startswith("model.vision_tower."): sd[k[19:]] = z.get_tensor(k).to(dt)
                elif "vision_adapter" in k or "vision_projection" in k: ad[k] = z.get_tensor(k).float()
    log("load", dt, t.load_state_dict(sd, strict=False, assign=True)); t.rotary_emb = M.MuseGlimmerVisionRotaryEmbedding(vc); t.eval(); t.patch_embedder.interpolation_padding = "border"
    a = torch.from_numpy(np.array(page(N, N))).float().permute(2, 0, 1) / 255 * 2 - 1; p = 14; g = N // p; F = torch.nn.functional
    x = a.reshape(3, g, p, g, p).permute(1, 3, 0, 2, 4)[:, :, None].expand(g, g, 2, 3, p, p).reshape(g * g, 6 * p * p).to(dt); y = t(x, torch.tensor([[1, g, g]])).last_hidden_state.float()
    y = F.gelu(F.linear(y, ad["model.vision_adapter.fc1.weight"])); y = F.gelu(F.linear(y, ad["model.vision_adapter.fc2.weight"])); return F.linear(y, ad["model.vision_projection.weight"]).numpy()
f32 = ref(torch.float32); log("f32 done")
for x in sorted(A): res(kind="ref_f32_border", arm=x, **cmp(f32, A[x]))
res(kind="ref_f32_border", arm="torch_bf16", **cmp(f32, ref(torch.bfloat16)))
print("JOB_DONE", flush=True)
