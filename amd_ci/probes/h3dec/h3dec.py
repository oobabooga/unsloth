"""MiniMax-H3 GGUF clip decode: arms of sd.cpp Vulkan builds (public models, no token). Lines "Z ..." are the result.
env: W work dir, ART results, ARMS "a,b,c", PASSES, STEPS0 (steps of pass 0, clip kept), SHAPE, PERF (shape of the op-timing runs or empty), PERF_ARMS, MEM, BUDGET_MIN, BINS_x url of extra arm x"""
import hashlib, json, os, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request, zipfile
from pathlib import Path
E = os.environ.get; W = Path(E("W", "/tmp/h3dec")).resolve(); ART = Path(E("ART", "out")).resolve(); W.mkdir(parents=True, exist_ok=True); ART.mkdir(parents=True, exist_ok=True)
WIN = os.name == "nt"; X = ".exe" if WIN else ""; T0 = time.time(); LIM = float(E("BUDGET_MIN", "120")) * 60
OUR = "https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-u8eda82b/sd-master-982-0518b34-u8eda82b-bin-" + ("win-vulkan-x64.zip" if WIN else "Linux-Ubuntu-22.04-x86_64-vulkan.zip")
UP = "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1300-43c763e/sd-master-43c763e-bin-" + ("win-vulkan-x64.zip" if WIN else "Linux-Ubuntu-24.04-x86_64-vulkan.zip")
NOA, NOF = {"SD_VULKAN_DISABLE_CM1_ATTN": "1"}, {"SD_VULKAN_DISABLE_CM1_F16_MATMUL": "1"}
PORT2 = "https://github.com/danielhanchen/sd-cpp-staging/releases/download/r21t-bins/h3w_" + ("win_head.zip" if WIN else "lin_head.tar.gz")  # PORT plus the FP16 multiply
FIN = "https://github.com/danielhanchen/sd-cpp-staging/releases/download/r21t-bins/h3final_" + ("win_%s.zip" if WIN else "lin_%s.tar.gz")  # the two final branches without test switches
PORT = "https://github.com/danielhanchen/sd-cpp-staging/releases/download/r21t-bins/h3attn_" + ("win_head.zip" if WIN else "lin_head.tar.gz")  # fork master be8c5165f6 plus the port
NEW = "https://github.com/danielhanchen/sd-cpp-staging/releases/download/r21t-bins/h3dec_lin_up2711.tar.gz"  # upstream d38b39e (with #2711) plus a tile count switch
STUDIO = ["--max-vram", "-1", "--flash-attn", "off,diffusion=on,te=auto"]  # what Studio adds to --offload-to-cpu for this model on Vulkan (sd_cpp_args.py)
FA, AUTO = ["--diffusion-fa"], []  # upstream: --diffusion-fa means "off,diffusion=flash", so its own default is no option
ARMS = {"a": (OUR, {}, FA), "b": (OUR, {"SD_H3_VAE_FLASH_ATTN": "1"}, FA), "c": (UP, {}, AUTO), "coff": (UP, {}, FA),
        **{k: (OUR, v, FA + ["--vae-tiling", "--vae-tile-size", t, "--vae-tile-overlap", o]) for k, t, o, v in (  # same engine, same latents, other tiles
            ("e8", "256x256", "0.125", {}), ("r50", "256x256", "0.5", {}), ("whole", "864x480", "0.25", {"SD_H3_VAE_FLASH_ATTN": "1"}))},
        "s": (OUR, {}, STUDIO), "u": (UP, {}, STUDIO), "ud": (UP, {"SD_VULKAN_DISABLE_CM1_ATTN": "1"}, STUDIO),
        **{k: (PORT2, v, STUDIO) for k, v in (("g0", {**NOA, **NOF}), ("ga", NOF), ("gf", NOA), ("g", {}), ("gv", {"SD_H3_VAE_FLASH_ATTN": "1"}))},  # both kernels off, attention only, multiply only, both, both + decoder flash attention
        **{k + n: (PORT2, v, ["--max-vram", m, "--flash-attn", "off,diffusion=on,te=auto"]) for k, v in (("mo", NOA), ("mn", {})) for n, m in (("fit", "14.302"), ("8", "8"))},  # attention off / on under a budget: 14.302 GiB = weights + today's buffer, just fits
        "gu": (PORT2, {"SD_R21T_UNROLLED": "1", "SD_R21T_GEMM": "u"}, STUDIO), "gs": (PORT2, {"SD_R21T_SMALL": "1", "SD_R21T_GEMM": "u"}, STUDIO), "gfa": (PORT2, {**NOA, "SD_R21T_GEMM": "a"}, STUDIO),  # unrolled matrices / 32 KiB panels / multiply with arrays
        "fa": (FIN % "attn", {}, STUDIO), "fh": (FIN % "head", {}, STUDIO), "fh0": (FIN % "head", {"SD_H3_VAE_FLASH_ATTN": "0"}, STUDIO), "cpu": (FIN % "head", {"SD_H3_VAE_FLASH_ATTN": "0"}, STUDIO + ["--backend", "vae=cpu"]),  # cpu: same latents, decoded in FP32
        **{k: (FIN.replace("h3final", "h3dec3") % "head", v, STUDIO + x) for k, v, x in (("m", {}, []), ("m0", {"SD_H3_VAE_FLASH_ATTN": "0"}, []), ("moff", NOF, []), ("mcpu", {"SD_H3_VAE_FLASH_ATTN": "0"}, ["--backend", "vae=cpu"]))},  # decode branch on merged #167: both, multiply only, as master, CPU decode
        "gas": (PORT2, NOF, STUDIO + ["--sage-attn"]), "g0s": (PORT2, {**NOA, **NOF}, STUDIO + ["--sage-attn"]),
        "r50g": (PORT2, NOF, STUDIO + ["--vae-tiling", "--vae-tile-size", "256x256", "--vae-tile-overlap", "0.5"]),
        "ref": (PORT2, {**NOA, **NOF}, ["--max-vram", "-1", "--flash-attn", "off,te=auto"]),
        "p": (PORT, {}, STUDIO), "p0": (PORT, {"SD_VULKAN_DISABLE_CM1_ATTN": "1"}, STUDIO), "p0f": (PORT, {"SD_VULKAN_DISABLE_CM1_ATTN": "1", "GGML_VK_DISABLE_FA_FLIP": "1"}, STUDIO),  # ggml's other kernel: how far two correct kernels are apart
        "ps": (PORT, {}, STUDIO + ["--sage-attn"]), "pv": (PORT, {"SD_H3_VAE_FLASH_ATTN": "1"}, STUDIO),
        "n": (NEW, {}, AUTO), "n15": (NEW, {"SD_TILE_MIN_OVERLAP4": "1"}, AUTO), "c15": (NEW, {"SD_TILE_MIN_OVERLAP4": "1", "SD_VULKAN_DISABLE_CM1_ATTN": "1"}, AUTO)}
for k, v in os.environ.items():
    if k.startswith("BINS_"): ARMS[k[5:].lower()] = (v, json.loads(E("ENV_" + k[5:], "{}")), AUTO if E("AUTO_" + k[5:]) else FA)
HF = "https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve/main/"
MODELS = {"dit": E("DIT", "minimax_h3_fl2va_pruned-Q4_K.gguf"), "te": "qwen3vl_32b_minimax_h3-Q2_K_M.gguf", "vae": "vae/minimax_h3_video_vae_fp16.safetensors", "avae": "vae/minimax_h3_audio_vae_fp32.safetensors"}
PROMPTS = ["A red fox running through a snowy forest at dawn, cinematic, 35mm film. Soft wind and footsteps in the snow.",
           "A street musician plays violin on a rainy city square at night, neon reflections on wet stones, people walk past with umbrellas. Violin music and rain.",
           "Waves crash against a lighthouse on a rocky coast in daylight, aerial shot flying around the tower, seagulls. Roaring surf and gull cries."]; PROMPT = PROMPTS[0]; R = []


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


ZI = {"dit": "unsloth/Z-Image-Turbo-GGUF/resolve/main/z-image-turbo-Q4_K_M.gguf", "te": "unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf", "vae": "Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors"}


def h3(arm, tag, shape, steps, keep=False, extra=None, image=False, prompt=PROMPT):
    url, env, flags = ARMS[arm]; c = cli(url); w, h, f = shape; out = ART / (f"{tag}_%d.png" if image else f"{tag}.avi")
    m = {k: get(("https://huggingface.co/" if image else HF) + q, W / "models" / Path(q).name) for k, q in (ZI if image else MODELS).items()}
    if not image:
        cmd = [c, "--mode", "vid_gen", "--diffusion-model", m["dit"], "--vae", m["vae"], "--audio-vae", m["avae"], "--llm", m["te"], "--prompt", prompt, "--cfg-scale", "1.0", "--width", w, "--height", h, "--rng", "cpu", "--fps", "24", "--video-frames", f,
               "--steps", steps, "--sampling-method", "res_multistep", "--scheduler", "simple", "--seed", "42", "--output", out, *E("MEM", "--offload-to-cpu").split(), *flags, "-v"]
    if image: cmd = [c, "--diffusion-model", m["dit"], "--vae", m["vae"], "--llm", m["te"], "--prompt", prompt, "--cfg-scale", "1.0", "--width", 1024, "--height", 1024, "--rng", "cpu", "--steps", steps, "--batch-count", 4, "--seed", "42", "--output", out, "--offload-to-cpu", *flags, "-v"]
    e = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; e.update(env); e.update(extra or {}); e["LD_LIBRARY_PATH"] = ":".join(filter(None, [str(c.parent), e.get("LD_LIBRARY_PATH")]))
    mem = Mem(); mem.start(); t = time.time(); L = []; end = t + max(60, LIM - (t - T0))
    p = subprocess.Popen([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=e, cwd=str(c.parent)); k = threading.Timer(end - t, p.kill); k.start()
    with open(ART / f"{tag}.log", "w", encoding="utf-8") as g:
        for b in p.stdout:
            s = b.decode("utf-8", "replace").rstrip().split("\r")[-1]; L.append((time.time() - t, s)); g.write(f"{L[-1][0]:8.2f} {s}\n")
            if re.search(r"sampling completed|sampl\w* completed in", s, re.I): mem.dec = True
    rc = p.wait(); k.cancel(); pk, dk = mem.take(); x = "\n".join(q for _, q in L)
    r = dict(cell=tag, arm=arm, steps=steps, rc=rc, wall=round(time.time() - t, 1), decode=[float(q[0] or q[1]) for q in re.findall(r"decode_first_stage completed, taking ([\d.]+)|vae_decode completed in ([\d.]+) s", x)], sample=[float(q[0] or q[1]) for q in re.findall(r"sampling completed, taking ([\d.]+)|sample completed in ([\d.]+) s", x)], tiles=[q[-120:] for _, q in L if re.search(r"num tiles|tiling: \d+ tiles", q)][:1], done=[f"{a:.1f} {q[-110:]}" for a, q in L if re.search(r"completed(,| in)|save result|saved", q)][-14:],
             fa=[q[-110:] for _, q in L if "lash attention" in q or "CM1" in q][:4], buf=sorted({q.strip()[-90:] for _, q in L if "compute buffer size" in q})[-8:], peak=pk, peak_decode=dk)
    if out.exists(): r["sha"] = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    if image: r["pics"] = {q.name: hashlib.sha256(q.read_bytes()).hexdigest()[:12] for q in sorted(ART.glob(f"{tag}_*.png"))}
    if rc != 0: r["error"] = x[-1500:]
    if out.exists() and not keep: out.unlink()
    rec(**r); return r


def op():  # one attention block without a model: error against double precision (small), time (big), all workspace sizes
    t = cli(FIN % "attn" if E("OPFIN") else PORT2).with_name("test-vulkan-sage" + X); t.chmod(0o755); d = W / "op.bin"
    def one(size, a, n, v):
        q = subprocess.run([str(t), "--attn", "flash", "--dump", str(d), *a], capture_output=True, text=True, env={**os.environ, **v, "LD_LIBRARY_PATH": str(t.parent)}, cwd=t.parent, timeout=900); x = q.stdout + q.stderr
        rec(cell=f"op_{size}_{n}", rc=q.returncode, out=hashlib.sha256(d.read_bytes()).hexdigest()[:12] if d.exists() else None, res=[l[-300:] for l in x.splitlines() if "RESULT" in l] or x[-600:]); d.unlink(missing_ok=True)
    U = {} if WIN else {"SD_R21T_UNROLLED": "1"}
    ws = [("def", {}), ("u", U), ("uO", {**U, "SD_R21T_VARIANT": "uO"}), ("aO", {"SD_R21T_VARIANT": "aO"}), ("a", {"SD_R21T_VARIANT": "a"}), ("off", NOA)]
    if WIN: ws.pop(1)
    if E("OPFIN"): ws = [("def", {}), ("off", NOA)]
    for n, v in ws: one("small", ["--tokens", "700,600", "--heads", "5", "--reps", "3", "--exact", "1"], n, v)
    ok = {r["cell"][9:] for r in R if r["cell"].startswith("op_small_") and r["rc"] == 0}; P("no crash:", sorted(ok)); ws = [w for w in ws if w[0] in ok]
    for n, v in ws + ws[::-1]: one("big", ["--tokens", "12483,2790", "--heads", "56", "--reps", "7"], n, v)
    ms = {}
    for r in R:
        m = re.search(r" ms=([\d.]+)", str(r.get("res"))) if r["cell"].startswith("op_big_") and r["rc"] == 0 else None
        if m: ms.setdefault(r["cell"][7:], []).append(float(m[1]))
    ms = {k: sum(v) / len(v) for k, v in ms.items() if k != "off"}; P("block ms", ms)
    if WIN and ms and "def" not in ms: best = min(ms, key=ms.get); os.environ["SD_R21T_VARIANT"] = best; P("default crashes, clips use", best)


def main():
    sh = [int(x) for x in E("SHAPE", "864,480,124").split(",")]; arms = E("ARMS", "a,b,c").split(","); st = int(E("STEPS0", "4"))
    if not WIN: P("host", subprocess.run("uname -r; vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo'; free -m | sed -n 2p; uptime", shell=True, capture_output=True, text=True).stdout.replace("\n", " | "))
    if E("PLAN"):  # "arm:steps[:keep][:perf]" separated by spaces, in this order
        for n, c in enumerate(E("PLAN").split()):
            a, k, *o = (c + ":0").split(":") if ":" not in c else c.split(":")
            if time.time() - T0 > LIM - 300: P("budget used, not run:", c); continue
            if a == "op":
                try: op()
                except Exception as e: rec(cell="op", error=repr(e)[-600:])  # noqa: BLE001
                continue
            try: h3(a, f"{n:02d}_{a}" + "".join("_" + q for q in o), [864, 480, 25] if "short" in o else sh, int(k), prompt=PROMPTS[next((int(q[1]) for q in o if q[0] == "p" and q[1:].isdigit()), 0)], image="zimage" in o, keep="keep" in o, extra={"GGML_VK_PERF_LOGGER": "1"} if "perf" in o else None)
            except Exception as e: rec(cell=c, error=repr(e)[-600:])  # noqa: BLE001
        P("=== DONE", len(R)); return
    if E("PERF", "864,480,25"):
        ps = [int(x) for x in E("PERF", "864,480,25").split(",")]
        for a in E("PERF_ARMS", E("ARMS", "a,b,c")).split(","):  # short runs first: every arm works, and which operations take the time
            h3(a, f"perf_{a}", ps, 1, extra={"GGML_VK_PERF_LOGGER": "1"})
    for i in range(int(E("PASSES", "3"))):
        for a in arms if i % 2 == 0 else arms[::-1]:
            if time.time() - T0 > LIM - 300: P("budget used, not run:", a, i); continue
            try: h3(a, f"{a}_{i}", sh, st if i == 0 else 1, keep=i == 0)
            except Exception as e: rec(cell=f"{a}_{i}", error=repr(e)[-600:])  # noqa: BLE001
    P("=== DONE", len(R))


if __name__ == "__main__": main()
