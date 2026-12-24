"""Vulkan attention arms of one sd.cpp build with MiniMax-H3 GGUF (public models, no token). Lines "Z ..." are the result.
env: W work dir, ART results, OSK lin|win, PLAN "op;refuse;same;steps;clip", ARMS "flash,sage,int8", SHAPE, STEPS, PASSES, CLIP_STEPS, MEM extra flags, BUDGET_MIN, BINS url base"""
import hashlib, json, os, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request, zipfile
from pathlib import Path
E = os.environ.get; W = Path(E("W", "/tmp/vksage")).resolve(); ART = Path(E("ART", "out")).resolve(); W.mkdir(parents=True, exist_ok=True); ART.mkdir(parents=True, exist_ok=True)
WIN = os.name == "nt"; OSK = "win" if WIN else "lin"; X = ".exe" if WIN else ""; T0 = time.time(); LIM = float(E("BUDGET_MIN", "100")) * 60
BINS = E("BINS", "https://github.com/danielhanchen/sd-cpp-staging/releases/download/r18r-bins"); HF = "https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve/main/"
DIT, TE, VAE, AVAE = E("DIT", "minimax_h3_fl2va_pruned-Q4_K.gguf"), "qwen3vl_32b_minimax_h3-Q2_K_M.gguf", "vae/minimax_h3_video_vae_fp16.safetensors", "vae/minimax_h3_audio_vae_fp32.safetensors"
PROMPT = "A red fox running through a snowy forest at dawn, cinematic, 35mm film. Soft wind and footsteps in the snow."; R = []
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
CUDA = E("CUDA_REL"); LIBS = []
def cuda_libs():
    if not CUDA or LIBS: return
    b = getattr(sys, "_base_executable", None) or sys.executable
    subprocess.run([b, "-m", "pip", "install", "-q", "--no-deps", "--target", str(W / "nv"), "nvidia-cublas-cu12==12.8.4.1", "nvidia-cuda-runtime-cu12==12.8.90"], check=True)
    LIBS.extend([*(str(p) for p in (W / "nv/nvidia").glob("*/lib")), *(d for d in ("/usr/lib64-nvidia", "/usr/local/nvidia/lib64") if os.path.isdir(d))]); P("host", subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip())
def bins(arm):
    if CUDA:
        cuda_libs(); d = W / "bin_cuda"
        if not d.exists(): tarfile.open(get(CUDA, W / "cuda.tar.gz")).extractall(d)
        c = next(d.rglob("sd-cli")); c.chmod(0o755); return c.parent
    d = W / f"bin_{arm}"
    if not d.exists():
        n = f"vksage_{OSK}_{arm}." + ("zip" if WIN else "tar.gz"); a = get(f"{BINS}/{n}", W / n)
        if WIN: zipfile.ZipFile(a).extractall(d)
        else: tarfile.open(a).extractall(d)
        P(arm, "binary", hashlib.sha256(a.read_bytes()).hexdigest()[:16])
    return d
def models(): return {k: get(HF + f, W / "models" / Path(f).name) for k, f in (("dit", DIT), ("te", TE), ("vae", VAE), ("avae", AVAE))}
class Mem(threading.Thread):  # amdgpu sysfs: card and shared memory, peak over idle
    def __init__(s): super().__init__(daemon=True); s.on = True; s.f = [p for q in ("mem_info_vram_used", "mem_info_gtt_used") for p in Path("/sys/class/drm").glob(f"card*/device/{q}")] if not WIN else []; s.base = s.rd(); s.pk = list(s.base)
    def rd(s):
        o = []
        for p in s.f:
            try: o.append(int(p.read_text()) / 2**20)
            except (OSError, ValueError): o.append(0)
        return o
    def run(s):
        while s.on: s.pk = [max(a, b) for a, b in zip(s.pk, s.rd())]; time.sleep(.2)
    def take(s): s.on = False; return {f"{p.parts[4]}_{p.name[9:-5]}": round(b - a) for p, a, b in zip(s.f, s.base, s.pk)}
def run(cmd, log, env=None, limit=5400, until=None):
    e = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; e.update(env or {}); e["LD_LIBRARY_PATH"] = ":".join([str(Path(cmd[0]).parent), *LIBS, *filter(None, [e.get("LD_LIBRARY_PATH")])]); m = Mem(); m.start(); t = time.time()
    with open(log, "wb") as f:
        p = subprocess.Popen([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=e, cwd=str(Path(cmd[0]).parent))
        end = time.time() + min(limit, max(60, LIM - (time.time() - T0))); rc = None
        while rc is None:
            try: rc = p.wait(1 if until else end - time.time())
            except subprocess.TimeoutExpired:
                if until and until in Path(log).read_bytes()[-20000:]: p.kill(); p.wait(); rc = 0
                elif time.time() > end: p.kill(); p.wait(); rc = "timeout"
    return rc, round(time.time() - t, 1), m.take(), Path(log).read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
def h3(arm, tag, w, h, f, steps, extra=(), env=None, keep=None, until=None):
    m = models(); d = bins(arm); out = ART / f"{tag}.avi"; mem = E("MEM", "--offload-to-cpu").split()
    cmd = [d / f"sd-cli{X}", "--mode", "vid_gen", "--diffusion-model", m["dit"], "--vae", m["vae"], "--audio-vae", m["avae"], "--llm", m["te"], "--prompt", PROMPT, "--cfg-scale", "1.0", "--width", w, "--height", h, "--rng", "cpu", "--fps", "24",
           "--video-frames", f, "--steps", steps, "--sampling-method", "res_multistep", "--scheduler", "simple", "--seed", "42", "--output", out, *mem, "--diffusion-fa", "-v", *extra]
    rc, wall, pk, x = run(cmd, ART / f"{tag}.log", env, until=until)
    its = [float(a) if u == "s/it" else 1 / float(a) for a, u in re.findall(r"([\d.]+)(s/it|it/s)", x)]; g = lambda p: [float(q) for q in re.findall(p, x)]  # noqa: E731
    r = dict(cell=tag, arm=arm, rc=rc, wall=wall, sampling=g(r"sampling completed, taking ([\d.]+) ?s"), it=[round(q, 2) for q in its[-int(steps):]], decode=g(r"decode\w* completed, taking ([\d.]+) ?s"), te=g(r"get_learned_condition completed, taking ([\d.]+) ?s"), compute_buffer=sorted(set(q.strip()[-90:] for q in re.findall(r"[^\n]*?(\S+ compute buffer size: [\d.]+ ?MB\(VRAM\))", x)))[-8:], peak=pk,
             sage=[q.strip()[-260:] for q in re.findall(r"[^\n]*(?:SageAttention|QKV projection of)[^\n]*", x)][:3] + [q.strip()[-200:] for q in re.findall(r"[^\n]*SageAttention in this graph[^\n]*", x)][-1:])
    if out.exists(): r["sha"] = hashlib.sha256(out.read_bytes()).hexdigest()[:16]; r["mb"] = round(out.stat().st_size / 2**20, 1)
    if rc != 0: r["error"] = (x[:300] + " ... " if x.startswith("[E]") else "") + "\n".join(re.findall(r"\[E\][^\n]*", x)[-4:]) + x[-500:]
    if "unknown argument" in x[:500]: rec(**r); P("STOP: the engine's parser refuses the command line"); sys.exit(3)
    if out.exists() and not keep: out.unlink()
    rec(**r); return r
def op():
    t = bins("head") / f"test-vulkan-sage{X}"; big = E("OP_BIG", "80,60,12483,2790")
    def one(tag, args, env=None):
        rc, wall, _, x = run([t, *args], ART / f"op_{tag}.log", env, 600); rec(cell=f"op_{tag}", rc=rc, res=(re.findall(r"RESULT[^\n]*", x) or [x[-400:]])[-1], dev=(re.findall(r"device [^\n]*", x) or [""])[0], sage=[q.strip()[-260:] for q in re.findall(r"[^\n]*SageAttention[^\n]*", x)][-1:])
    J = {"SD_VK_SAGE_JOIN": "1"}; N = {"SD_VK_SAGE_SPLIT": "0"}; M = lambda m: {"SD_VK_SAGE_MODE": m}  # noqa: E731
    for shape, toks, heads, reps in (("small", "60,40,900,300", "4", "3"), ("two", "700,600", "4", "3"), ("six", "7,33,64,500,1,400", "4", "3"), ("big", big, "56", "7")):
        if shape not in E("OP_SHAPES", "small,two,six,big"): continue
        d = lambda n: ["--tokens", toks, "--heads", heads, "--reps", reps, "--dump", str(ART / f"d_{shape}_{n}.bin")]  # noqa: E731
        one(f"{shape}_flash", ["--attn", "flash", *d("flash")])
        for n, v in (("sage", None), ("nosplit", N), ("joined", J), ("sage1", M("sage1")), ("sage2", M("sage2")), ("sage2pp", M("sage2++")), ("int8", M("int8"))):
            if n in E("OP_MODES", "sage,nosplit,joined,sage1,sage2,sage2pp,int8").split(","): one(f"{shape}_{n}", d(n), v)
        one(f"{shape}_flash_again", ["--attn", "flash", *d("flash2")])
        try:
            import array
            def rd(n): a = array.array("f"); a.frombytes((ART / f"d_{shape}_{n}.bin").read_bytes()[:4 * 4_000_000]); return a
            f = rd("flash"); den = sum(v * v for v in f) ** .5
            for n in ("sage", "nosplit", "joined", "sage1", "sage2", "sage2pp", "int8", "flash2"):
                if (ART / f"d_{shape}_{n}.bin").exists(): g = rd(n); P("DIST", shape, n, "to flash %.3e" % (sum((a - b) ** 2 for a, b in zip(f, g)) ** .5 / den))
            s, n = rd("sage"), rd("nosplit"); P("DIST", shape, "sage against nosplit: max difference %.3e, equal %s" % (max(abs(a - b) for a, b in zip(s, n)), s == n))
        except Exception as e: P("DIST failed", shape, repr(e)[:200])  # noqa: BLE001
        for q in ART.glob("d_*.bin"): q.unlink()
def nvvk():  # the Vulkan build on an NVIDIA card of a cloud machine: works, falls back or refuses
    global CUDA
    subprocess.run("apt-get update >/dev/null 2>&1; apt-get install -y -q libvulkan1 vulkan-tools >/dev/null 2>&1", shell=True)
    lib = next((q for d in ("/usr/lib64-nvidia", "/usr/lib/x86_64-linux-gnu") for q in Path(d).glob("libGLX_nvidia.so.0")), None); P("nvvk library", lib)
    icd = W / "nvidia_icd.json"; icd.write_text(json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(lib or "libGLX_nvidia.so.0"), "api_version": "1.3.277"}}))
    env = {"VK_ICD_FILENAMES": str(icd), "VK_DRIVER_FILES": str(icd)}
    P("nvvk", subprocess.run("vulkaninfo --summary 2>&1 | grep -E 'deviceName|driverInfo|ERROR|rror' | head -6", shell=True, capture_output=True, text=True, env={**os.environ, **env}).stdout.strip())
    keep, CUDA = CUDA, None
    try:
        t = bins("head") / "test-vulkan-sage"
        for n, a in (("flash", ["--attn", "flash"]), ("sage", [])):
            rc, _, _, x = run([t, "--tokens", E("OP_BIG", "80,60,12483,2790"), "--heads", "56", "--reps", "5", *a], ART / f"nvvk_{n}.log", env, 600); rec(cell=f"nvvk_{n}", rc=rc, res=(re.findall(r"RESULT[^\n]*", x) or [x[-500:]])[-1], dev=(re.findall(r"device [^\n]*", x) or [""])[0])
        for n, x in (("flash", ()), ("sage", ("--sage-attn",))): h3("head", f"nvvk_h3_{n}", 512, 288, 25, 2, x, env)
    finally: CUDA = keep
def main():
    w, h, f = [int(x) for x in E("SHAPE", "864,480,124").split(",")]; st = int(E("STEPS", "4")); arms = E("ARMS", "flash,sage").split(",")
    A = {"flash": ((), None), "sage": (("--sage-attn",), None), "nosplit": (("--sage-attn",), {"SD_VK_SAGE_SPLIT": "0"}), "int8": (("--sage-attn",), {"SD_VK_SAGE_MODE": "int8"}), "sage1": (("--sage-attn",), {"SD_VK_SAGE_MODE": "sage1"})}
    for part in E("PLAN", "op;refuse;same;steps").split(";"):
        if time.time() - T0 > LIM: P("budget used, not run:", part); continue
        try:
            if part == "op": op()
            elif part == "refuse": h3("base", "refuse_base", 256, 256, 9, 1, ("--sage-attn",))
            elif part == "same":
                h3("base", "refuse_base", 256, 256, 9, 1, ("--sage-attn",))
                a, b = h3("base", "same_base", 512, 288, 25, 2), h3("head", "same_head", 512, 288, 25, 2); P("SAME default picture", a.get("sha") == b.get("sha") and a.get("sha") is not None)
            elif part == "steps":
                for i in range(int(E("PASSES", "2"))):
                    for a in arms if i % 2 == 0 else arms[::-1]: h3("head", f"steps_{a}_{i}", w, h, f, st, *A[a], until=b"sampling completed")
            elif part == "small":  # one projection chunk per segment: speed, then the picture of each arm
                a3 = [int(x) for x in E("SMALL", "864,480,49").split(",")]
                for i in range(2):
                    for a in arms if i % 2 == 0 else arms[::-1]: h3("head", f"small_{a}_{i}", *a3, 6, *A[a], until=b"sampling completed" if i else None, keep=True)
                g = {r["cell"]: r.get("sha") for r in R}; P("SAME sage and nosplit picture", g.get("small_sage_0") == g.get("small_nosplit_0") and g.get("small_sage_0") is not None, g.get("small_sage_0"), g.get("small_nosplit_0"))
            elif part == "clip":
                cs = E("CLIP_STEPS", "20").split(",")
                for n in cs:
                    for a in E("CLIP_ARMS", "flash,sage").split(","): h3("head", f"clip_{a}" + (f"_{n}" if len(cs) > 1 else ""), w, h, f, int(n), *A[a], keep=True)
            elif part == "nvvk": nvvk()
        except Exception as e: rec(cell=part, error=repr(e)[-600:])  # noqa: BLE001
    P("=== DONE", len(R))
if __name__ == "__main__": main()
