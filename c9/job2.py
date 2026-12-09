"""C9 follow-up: upstream sd.cpp CLI with and without --mmap, and Studio's pinned fork CLI with --mmap (Studio's flag),
same files / sampling as Studio's sd-server on each model, ABBA, 2 timed renders + 1 untimed first per arm.
Answers: was the upstream arm of run 1 slowed by --mmap (lazy, unrepacked weights), and is the fork faster as a CLI?
"""
import json, os, re, shlex, subprocess, sys, threading, time
from pathlib import Path

WORK = Path.cwd()
ART = WORK / "art"; ART.mkdir(exist_ok=True)
OUT = WORK / "out"; OUT.mkdir(exist_ok=True)
T0 = time.time()
UP_TAG = "master-1206-baf0da0"
PIN_TAG = "master-982-0518b34-ub8ee94c"
HIDE = {"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1", "GGML_VK_VISIBLE_DEVICES": ""}
PROMPTS = ["a photo of a red fox sitting in fresh snow, golden hour, detailed fur",
           "a cozy reading nook with a cat sleeping on a pile of books, warm afternoon sunlight",
           "a lighthouse on a rocky cliff during a storm, dramatic waves, oil painting"]
SEED0 = 20261208
ROWS = {
    "flux3_klein": dict(steps=16, files={
        "--diffusion-model": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q6_K.gguf"),
        "--vae": ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"),
        "--llm": ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf")},
        extra=["--sampling-method", "euler", "--flow-shift", "16.0", "--cfg-scale", "1.0"]),
    "zimage_turbo": dict(steps=8, files={
        "--diffusion-model": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q6_K.gguf"),
        "--vae": ("unsloth/FLUX.1-schnell", "ae.safetensors"),
        "--llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf")},
        extra=["--scheduler", "simple", "--cfg-scale", "1.0"]),
    "flux2_klein4b": dict(steps=4, files={
        "--diffusion-model": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q8_0.gguf"),
        "--vae": ("unsloth/FLUX.2-dev", "vae/diffusion_pytorch_model.safetensors"),
        "--llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf")},
        extra=["--vae-format", "flux2", "--cfg-scale", "1.0"]),
}
ARMS = {"up_nommap": ("up", []), "up_mmap": ("up", ["--mmap"]), "pin_mmap": ("pin", ["--mmap"])}
BIN = {}


def log(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def sh(cmd, logf):
    with open(logf, "a") as fh:
        r = subprocess.run(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"failed rc={r.returncode}: {cmd}")


def setup_up():
    lg = str(ART / "build_up.log")
    src, bd = WORK / "src_up", WORK / "build_up"
    sh(f"git clone -q --depth 1 --branch {UP_TAG} https://github.com/leejet/stable-diffusion.cpp {src} && "
       f"git -C {src} submodule update --init --depth 1 --recursive", lg)
    sh(f"cmake -S {src} -B {bd} -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF", lg)
    sh(f"cmake --build {bd} -j {os.cpu_count()} --target sd-cli", lg)
    BIN["up"] = str(next(p for p in bd.rglob("sd-cli") if p.is_file()))


def setup_pin():
    lg = str(ART / "pin.log")
    d = WORK / "pin"
    z = f"sd-{PIN_TAG}-bin-Linux-Ubuntu-22.04-x86_64.zip"
    sh(f"curl -sSfL -o {WORK}/pin.zip https://github.com/unslothai/stable-diffusion.cpp/releases/download/{PIN_TAG}/{z} && "
       f"mkdir -p {d} && cd {d} && python3 -m zipfile -e {WORK}/pin.zip .", lg)
    exe = next(d.rglob("sd-cli"))
    for f in exe.parent.iterdir():
        f.chmod(0o755)
    BIN["pin"] = str(exe)


def fetch():
    from huggingface_hub import hf_hub_download
    P = {}
    for row, R in ROWS.items():
        for flag, (repo, f) in R["files"].items():
            for _ in range(4):
                try:
                    P[(row, flag)] = hf_hub_download(repo, f, token=False)
                    break
                except Exception as e:  # noqa: BLE001
                    log("retry", repo, f, e)
                    time.sleep(15)
    return P


PAT = {"te_ms": r"encode_prompt completed in ([\d.]+) ms", "te_s": r"encode_prompt completed in ([\d.]+) s",
       "sample": r"sample completed in ([\d.]+) s", "vae": r"vae_decode completed in ([\d.]+) s",
       "sampling_fork": r"sampling completed, taking ([\d.]+)s", "generate_fork": r"generate_image completed in ([\d.]+)s",
       "vae_fork": r"decode_first_stage completed, taking ([\d.]+)s", "te_fork": r"get_learned_condition completed, taking ([\d.]+)s",
       "load_fork": r"loading tensors completed, taking ([\d.]+)s"}


def run(row, arm, rep, prompt, seed, P):
    R = ROWS[row]
    b, flags = ARMS[arm]
    out = OUT / f"{row}_{arm}_r{rep}.png"
    cmd = ["nice", "-n", "10", BIN[b]]
    for flag in R["files"]:
        cmd += [flag, P[(row, flag)]]
    cmd += R["extra"] + flags + ["--prompt", prompt, "--width", "512", "--height", "512", "--steps", str(R["steps"]),
                                 "--seed", str(seed), "--output", str(out)]
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, LD_LIBRARY_PATH=str(Path(BIN[b]).parent), **HIDE))
    wall = time.time() - t
    txt = p.stdout + p.stderr
    res = {"row": row, "arm": arm, "rep": rep, "rc": p.returncode, "wall_s": round(wall, 2), "loadavg1": os.getloadavg()[0]}
    for k, pat in PAT.items():
        m = re.findall(pat, txt)
        if m:
            res[k] = float(m[-1]) if k != "load_fork" else round(sum(map(float, m)), 2)
    m = re.search(r"n_threads\D+(\d+)|(\d+) threads", txt)
    keep = [ln for ln in txt.splitlines() if "%|" not in ln and not ln.startswith("  |")]
    (ART / f"log_{row}_{arm}_r{rep}.txt").write_text(" ".join(map(shlex.quote, cmd)) + "\n" + "\n".join(keep[-200:]))
    print("RESULT " + json.dumps(res), flush=True)
    with open(ART / "results2.jsonl", "a") as fh:
        fh.write(json.dumps(res) + "\n")


def main():
    log(subprocess.run("lscpu | grep -E 'Model name|Core|Thread'; free -g | head -2", shell=True, capture_output=True, text=True).stdout)
    errs = {}
    holder = {}

    def go(name, fn):
        try:
            r = fn()
            if r is not None:
                holder[name] = r
        except Exception as e:  # noqa: BLE001
            errs[name] = str(e)
    ths = [threading.Thread(target=go, args=a) for a in (("up", setup_up), ("pin", setup_pin), ("fetch", fetch))]
    [t.start() for t in ths]
    [t.join() for t in ths]
    log("setup errors", errs, BIN)
    P = holder.get("fetch", {})
    arms = [a for a in ARMS if ARMS[a][0] in BIN]
    for row in ROWS:
        for a in arms:  # untimed first run per arm (page cache + first-touch)
            run(row, a, 0, PROMPTS[2], SEED0 + 999, P)
        for rep in (1, 2):
            order = arms if rep == 1 else list(reversed(arms))
            for a in order:
                run(row, a, rep, PROMPTS[rep - 1], SEED0 + rep, P)
    log("JOB DONE")


if __name__ == "__main__":
    main()
