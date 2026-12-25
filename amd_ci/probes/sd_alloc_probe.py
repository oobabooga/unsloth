#!/usr/bin/env python3
"""Renders with the Vulkan release bundle after swapping in the libggml-base built from this checkout's ggml patches."""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path

TAG = "master-982-0518b34-ube8c516"
NAME = f"sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan"
REPO = "https://github.com/unslothai/stable-diffusion.cpp"
HF = "https://huggingface.co"
MODELS = {
    "SD": f"{HF}/second-state/stable-diffusion-v1-5-GGUF/resolve/main/stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf",
    "ZI": f"{HF}/unsloth/Z-Image-Turbo-GGUF/resolve/main/z-image-turbo-Q4_K_M.gguf",
    "TE": f"{HF}/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
    "VAE": f"{HF}/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
}
SD = ["-m", "SD", "--cfg-scale", "7"]
ZI = ["--diffusion-model", "ZI", "--llm", "TE", "--vae", "VAE", "--cfg-scale"]
SCENES = {
    "sd15_512": SD + ["-W", "512", "-H", "512", "--steps", "8"],
    "sd15_batch2_separate_cfg": SD + ["-W", "512", "-H", "384", "--steps", "6", "-b", "2", "--batched-cfg", "off"],
    "sd15_max_vram": SD + ["-W", "512", "-H", "512", "--steps", "6", "--max-vram", "0.9", "--offload-to-cpu"],
    "sd15_img2img_tiled_vae": SD + ["-W", "768", "-H", "512", "--steps", "6", "--vae-tiling", "-i", "INIT", "--strength", "0.6"],
    "zimage_512": ZI + ["1", "-W", "512", "-H", "512", "--steps", "4"],
    "zimage_cfg_max_vram": ZI + ["3", "-W", "512", "-H", "512", "--steps", "4", "--max-vram", "2.5", "--offload-to-cpu"],
    "zimage_cfg_easycache": ZI + ["3", "-W", "640", "-H", "512", "--steps", "8", "--cache-mode", "easycache"],
}
PROMPT = ["-p", "a lighthouse on a cliff at sunset, oil painting", "-n", "blurry", "--seed", "42", "-v"]


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    r = subprocess.run(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", **kw)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}): {r.stdout[-1500:]}")
    return r.stdout


def fetch(url, dest):
    if not dest.exists():
        print("get", url, flush=True)
        part = dest.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 22)
        part.rename(dest)
    return dest


def toolchain(shared):
    env = dict(os.environ)
    vt = shared / "tools"
    if not vt.exists():
        sh([sys.executable, "-m", "venv", vt])
        sh([vt / "bin/python", "-m", "pip", "install", "-q", "cmake", "ninja"] + ([] if shutil.which("g++") else ["ziglang"]))
    env["PATH"] = f"{vt / 'bin'}:{env['PATH']}"
    if not shutil.which("g++"):
        for tool in ("cc", "c++"):
            w = vt / "bin" / f"zig-{tool}"
            w.write_text(f'#!/bin/sh\nexec "{vt}/bin/python" -m ziglang {tool} "$@"\n', encoding="utf-8")
            w.chmod(0o755)
        env.update(CC=str(vt / "bin/zig-cc"), CXX=str(vt / "bin/zig-c++"))
    return env, "g++" if shutil.which("g++") else "zig"


def ggml_base(checkout, work, env):
    pin = sh(["git", "-C", checkout, "ls-tree", "HEAD", "ggml"]).split()[2]
    g = work / "ggml"
    g.mkdir()
    sh(["git", "init", "-q", g])
    sh(["git", "-C", g, "fetch", "-q", "--depth", "1", "https://github.com/leejet/ggml", pin])
    sh(["git", "-C", g, "checkout", "-q", "FETCH_HEAD"])
    patches = sorted((checkout / "scripts/unsloth/ggml-patches").glob("*.patch"))
    for p in patches:
        sh(["git", "-C", g, "apply", p.resolve()])
    f = g / "src/ggml-alloc.c"
    s = f.read_text(encoding="utf-8")
    def after(a, line):
        nonlocal s
        assert s.count(a) == 1, a
        s = s.replace(a, a + line)
    after("    size_t min_hash_size = graph->n_nodes + graph->n_leafs;\n", '    if (!no_alloc) fprintf(stderr, "\\n[ALLOC] plan\\n");\n')
    after("bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {\n", '    fprintf(stderr, "\\n[ALLOC] ask\\n");\n')
    checks = "ggml_gallocr_plan_fits" in s
    if checks:
        after("    if (galloc->check_graph && !ggml_gallocr_plan_fits(galloc, graph)) {\n", '        fprintf(stderr, "\\n[ALLOC] other_graph\\n");\n')
    f.write_text(s, encoding="utf-8")
    flag = "-DGGML_MAX_NAME=160"
    assert "GGML_MAX_NAME=160" in (checkout / "CMakeLists.txt").read_text(encoding="utf-8")
    sh(["cmake", "-G", "Ninja", "-S", g, "-B", work / "b", "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=ON", "-DGGML_CPU=OFF",
        "-DGGML_OPENMP=OFF", f"-DCMAKE_C_FLAGS={flag}", f"-DCMAKE_CXX_FLAGS={flag}"], env=env)
    sh(["cmake", "--build", work / "b", "--target", "ggml-base"], env=env)
    so = [p for p in (work / "b").rglob("libggml-base.so*") if not p.is_symlink()]
    return so[0], len(patches), checks


def render(bundle, args, out):
    out.mkdir(parents=True)
    env = dict(os.environ, LD_LIBRARY_PATH=str(bundle))
    t = time.time()
    r = subprocess.run([str(bundle / "sd-cli"), *args, *PROMPT, "-o", str(out / ("o_%d.png" if "-b" in args else "o.png"))], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=1200)
    log = r.stdout
    (out / "log.txt").write_text(log, encoding="utf-8")
    pics = sorted(out.glob("*.png"))
    res = {"rc": r.returncode, "sha": [hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in pics], "secs": round(time.time() - t, 1),
           "plans": log.count("[ALLOC] plan"), "asks": log.count("[ALLOC] ask"), "other_graph": log.count("[ALLOC] other_graph"),
           "vulkan": sorted(set(re.findall(r"(?:Vulkan\d+|ggml_vulkan)[^\n]{0,110}", log)), key=lambda x: ("AMD" not in x and "Radeon" not in x, x))[:4],
           "segments": max([int(x) for x in re.findall(r"using (\d+) segments", log)] or [0])}
    if r.returncode or not pics:
        res["tail"] = log[-1500:]
    print(out.name, json.dumps(res), flush=True)
    return res, pics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    a.checkout, a.out = a.checkout.resolve(), a.out.resolve()
    obs = {"scenes": {}}
    try:
        shared = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "sd_alloc"
        shared.mkdir(parents=True, exist_ok=True)
        work = shared / a.state
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        obs["icd"] = [os.path.basename(p) for p in glob.glob("/usr/share/vulkan/icd.d/*.json")]
        stock = shared / NAME
        if not stock.exists():
            with zipfile.ZipFile(fetch(f"{REPO}/releases/download/{TAG}/{NAME}.zip", shared / "bundle.zip")) as z:
                z.extractall(shared)
            for x in stock.glob("sd-*"):
                x.chmod(0o755)
        env, obs["compiler"] = toolchain(shared)
        so, obs["patches"], obs["checks_graph"] = ggml_base(a.checkout, work, env)
        mine = work / "bundle"
        shutil.copytree(stock, mine)
        shutil.copy(so, mine / "libggml-base.so.0")
        files = {k: str(fetch(u, shared / u.rsplit("/", 1)[1])) for k, u in MODELS.items()}
        if a.state == "base":
            obs["stock"] = render(stock, [files.get(x, x) for x in SCENES["sd15_512"]], work / "stock")[0]
        init = None
        for name, args in SCENES.items():
            if a.only and name not in a.only.split(","):
                continue
            runs = []
            for rep in range(2):
                res, pics = render(mine, [str(init) if x == "INIT" else files.get(x, x) for x in args], work / f"{name}_{rep}")
                runs.append(res)
                if name == "sd15_512" and pics:
                    init = pics[0]
            obs["scenes"][name] = runs
            a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    except Exception:
        obs["error"] = traceback.format_exc()[-3000:]
        print(obs["error"], flush=True)
    a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
