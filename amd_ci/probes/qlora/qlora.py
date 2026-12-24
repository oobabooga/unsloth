"""Qwen-Image 2512 GGUF on sd.cpp's pinned Vulkan build with the 4-step Lightning LoRA, staged by Studio's own code (code.patch on unsloth main). Public models, no token. Lines "Z ..." are the result."""
import hashlib, json, os, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request, zipfile
from pathlib import Path
E = os.environ.get; W = Path(E("W", "/tmp/qlora")).resolve(); ART = Path(E("ART", "out")).resolve(); W.mkdir(parents=True, exist_ok=True); ART.mkdir(parents=True, exist_ok=True); HERE = Path(__file__).resolve().parent
WIN = os.name == "nt"; X = ".exe" if WIN else ""; T0 = time.time(); R = []; BASE = "64bb8021d7cec93318e627119726aa09ea557634"
URL = "https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-u8eda82b/sd-master-982-0518b34-u8eda82b-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"
H = "https://huggingface.co/"; M = {"dit": H + "unsloth/Qwen-Image-2512-GGUF/resolve/main/qwen-image-2512-Q4_K_M.gguf", "te": H + "unsloth/Qwen2.5-VL-7B-Instruct-GGUF/resolve/main/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "vae": H + "Qwen/Qwen-Image/resolve/main/vae/diffusion_pytorch_model.safetensors", "lora": H + "lightx2v/Qwen-Image-2512-Lightning/resolve/main/Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors"}
PROMPT = "A red fox reading a book on a wooden bench in a sunny autumn park, a paper sign beside it says OPEN, detailed photo"


def P(*a): print("Z", f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def rec(**k): R.append(k); (ART / "results.json").write_text(json.dumps(R, indent=1), encoding="utf-8"); P(json.dumps(k))


def get(url, dst):
    if dst.exists(): return dst
    dst.parent.mkdir(parents=True, exist_ok=True); tmp = dst.with_name(dst.name + ".part")
    for i in range(5):
        c = shutil.which("curl") or shutil.which("curl.exe")
        if c: rc = subprocess.run([c, "-fsSL", "--retry", "5", "-C", "-", "-o", str(tmp), url]).returncode
        else: urllib.request.urlretrieve(url, tmp); rc = 0
        if rc == 0: tmp.replace(dst); return dst
        time.sleep(5)
    raise RuntimeError(f"download failed: {url}")


def cli(url):
    d = W / ("bin_" + hashlib.sha256(url.encode()).hexdigest()[:8])
    if not d.exists():
        a = get(url, W / (d.name + (".zip" if url.endswith(".zip") else ".tar.gz")))
        if url.endswith(".zip"):
            with zipfile.ZipFile(a) as z:
                for i in z.infolist():
                    p = Path(z.extract(i, d))
                    if (i.external_attr >> 28) == 0xA and not WIN: t = p.read_text(); p.unlink(); p.symlink_to(t)
        else: tarfile.open(a).extractall(d)
        P("binary", url.rsplit("/", 1)[-1], hashlib.sha256(a.read_bytes()).hexdigest()[:16])
    c = next(p for p in d.rglob("sd-cli" + X)); c.chmod(0o755); return c


class Mem(threading.Thread):  # amdgpu sysfs: card and shared memory, peak over idle, with a separate peak for the decode phase
    def __init__(s): super().__init__(daemon=True); s.on = True; s.dec = False; s.f = [p for q in ("mem_info_vram_used", "mem_info_gtt_used") for p in Path("/sys/class/drm").glob(f"card*/device/{q}")] if not WIN else []; s.base = s.rd(); s.pk = list(s.base); s.dk = list(s.base)
    def rd(s):
        o = []
        for p in s.f:
            try: o.append(int(p.read_text()) / 2**20)
            except (OSError, ValueError): o.append(0)
        return o
    def run(s):
        while s.on:
            v = s.rd(); s.pk = [max(a, b) for a, b in zip(s.pk, v)]
            if s.dec: s.dk = [max(a, b) for a, b in zip(s.dk, v)]
            time.sleep(.2)
    def take(s): s.on = False; n = [p.name[9:-5] for p in s.f]; return {k: round(b - a) for k, a, b in zip(n, s.base, s.pk)}, {k: round(b - a) for k, a, b in zip(n, s.base, s.dk)}


def stage():
    """Studio's own staging of the published file, main with the patch."""
    t = W / "unsloth"
    if not t.exists():
        for c in (["git", "init", "-q", str(t)], ["git", "-C", str(t), "fetch", "-q", "--depth", "1", "--filter=blob:none", "https://github.com/unslothai/unsloth", BASE], ["git", "-C", str(t), "sparse-checkout", "set", "studio/backend"], ["git", "-C", str(t), "checkout", "-q", "FETCH_HEAD"], ["git", "-C", str(t), "apply", str(HERE / "code.patch")], [sys.executable, "-m", "pip", "install", "-q", "--target", str(W / "pip"), "structlog", "huggingface_hub", "pydantic", "fastapi", "httpx"]): subprocess.run(c, check=True)
    code = "import sys; sys.path[:0] = [%r, %r]; from pathlib import Path; from core.inference import diffusion_lora as d; r = d.materialize_native_dir([d.ResolvedLora('lightx2v/Qwen-Image-2512-Lightning', 'lightning', %r, 'safetensors', 1.0)], Path(%r), real_files=True, family='qwen-image'); print('STAGED', r[0].alias, r[0].path, d.supports_lora(engine='sd_cpp', family='qwen-image', model_kind='gguf', transformer_quant=None))" % (str(t / "studio/backend"), str(W / "pip"), str(get(M["lora"], W / "models/lora.safetensors")), str(W / "loras"))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True); P(p.stdout.strip()[-300:], p.stderr[-1500:] if p.returncode else ""); assert p.returncode == 0


def pic(tag, lora=None):
    m = {k: get(M[k], W / "models" / (k + Path(M[k]).suffix)) for k in ("dit", "te", "vae")}; c = cli(URL); out = ART / f"{tag}.png"
    cmd = [c, "--diffusion-model", m["dit"], "--vae", m["vae"], "--qwen2vl", m["te"], "-p", PROMPT + (f" <lora:lightning:{lora}>" if lora else ""), "--cfg-scale", "1.0", "-W", 512, "-H", 512, "--steps", 4, "--sampling-method", "euler", "--scheduler", "simple", "--flow-shift", "3.0", "--seed", 7, "-o", out, "--diffusion-fa", "-v"] + (["--lora-model-dir", W / "loras", "--lora-apply-mode", "auto"] if lora else [])
    e = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; e["LD_LIBRARY_PATH"] = ":".join(filter(None, [str(c.parent), e.get("LD_LIBRARY_PATH")])); mem = Mem(); mem.start(); t = time.time()
    p = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, cwd=str(c.parent), timeout=1800); x = p.stdout.decode("utf-8", "replace").replace("\r", "\n"); (ART / f"{tag}.log").write_text(x, encoding="utf-8"); pk, _ = mem.take()
    r = dict(cell=tag, rc=p.returncode, wall=round(time.time() - t, 1), peak=pk, device=sorted(set(re.findall(r"(?:ggml_vulkan|Vulkan)[^\n]*(?:Radeon|AMD)[^\n]*", x)))[:2], steps=re.findall(r"4/4 - ([\d.]+s/it|[\d.]+it/s)", x)[-1:], lora=[q.strip()[-150:] for q in x.splitlines() if re.search(r"lora", q, re.I) and re.search(r"appl|unused|skip|tensors", q, re.I)][:8], times=[q.strip()[-110:] for q in x.splitlines() if "taking" in q][-8:])
    if out.exists(): r["sha"] = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    if p.returncode: r["error"] = x[-1500:]
    rec(**r)


def main():
    P("host", subprocess.run("uname -r; vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo'; free -m | sed -n 2p", shell=True, capture_output=True, text=True).stdout.replace("\n", " | "))
    stage()
    if E("STAGE_ONLY"): return
    for tag, lora in (("vk_plain", None), ("vk_lightning", 1), ("vk_half", 0.5), ("vk_lightning_again", 1)): pic(tag, lora)
    P("=== DONE", len(R))


if __name__ == "__main__": main()
