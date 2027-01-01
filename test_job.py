import subprocess as sp, os, pathlib, sys, tarfile
H = pathlib.Path(__file__).resolve().parent; os.chdir(H)
def sh(c, **e): print("$", c, e, flush=True); return sp.run(c, shell=True, env={**os.environ, **e}).returncode
sh("(sudo -n true 2>/dev/null && S=sudo; $S apt-get update -qq; $S apt-get install -y -qq xz-utils libvulkan1 vulkan-tools libnvidia-gl-$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | cut -d. -f1) 2>&1 | tail -2); python3 -c 'import numpy' || pip install -q numpy; vulkaninfo --summary 2>&1 | grep -i -E 'deviceName|driverInfo|error'; nvidia-smi | head -14; free -g | head -2; nproc")
R = "https://github.com/unslothai/audio.cpp/releases/download/"; V = R + "v0.9.10-preview-unsloth.1/audio-v0.9.10-preview-unsloth.1-bin-ubuntu-x64-vulkan.tar.gz"
run = lambda lab, pkg, be, cases, *s, **e: sh(f"python3 -u longclip.py {pkg} w out {be} {cases} --label {lab} " + " ".join("--set " + x for x in s), **e)
cmp = lambda a, b: sh(f"python3 compare.py out {a} {b}")
sh("for f in vulkan slim; do curl -sSfLO https://raw.githubusercontent.com/danielhanchen/unsloth-staging-2/9868bd301e74ee8d314406fd368096bd5f23a089/long-$f.tar.xz; done; mkdir -p new && tar xJf long-vulkan.tar.xz -C new; ls new | head -30")
G = "GGML_VK_FORCE_MAX_BUFFER_SIZE"
ALL = "pocket:5,pocket:10,pocket:20,pocket:40,pocket:60,irodori:5,irodori:7,irodori:10,irodori:20,irodori:30,irodori:60,clone:5:20,clone:5:60"
part = sys.argv[1] if len(sys.argv) > 1 else "vulkan"
if part == "vulkan":
    run("base", V, "vulkan", ALL); run("new", "new", "vulkan", ALL); cmp("base", "new")
    run("base2g", V, "vulkan", ALL, **{G: "2147483648"}); run("new2g", "new", "vulkan", ALL, **{G: "2147483648"}); cmp("new", "new2g")
    run("new1g", "new", "vulkan", ALL, **{G: "1073741824"}); cmp("new", "new1g")
    # the convolutions alone: no windows
    run("conv2g", "new", "vulkan", "irodori:5,irodori:20,irodori:30,irodori:60", "irodori_tts_v5.codec_decode_chunk_steps=0", "irodori_tts_v5.codec_encode_chunk_steps=0", **{G: "2147483648"}); cmp("conv2g", "new"); cmp("base", "conv2g")
if part == "big" or part == "vulkan":
    BIG = "irodori:20,audiosr:14:irodori_20,ace:10,ace:18,ace:40,fish:10,fish:40"
    run("bbase", V, "vulkan", BIG); run("bnew", "new", "vulkan", BIG); cmp("bbase", "bnew")
    run("bbase2g", V, "vulkan", BIG, **{G: "2147483648"}); run("bnew2g", "new", "vulkan", BIG, **{G: "2147483648"}); cmp("bnew", "bnew2g")
if part == "vulkan":
    # the whole clip on the processor, same latents
    run("whole", "new", "vulkan", "irodori:20,irodori:30", "irodori_tts_v5.codec_backend=cpu", "irodori_tts_v5.codec_decode_chunk_steps=0"); cmp("whole", "new"); cmp("whole", "base")
if part == "cuda" or part == "vulkan" and not os.environ.get("NO_CUDA"):
    LT = "b13729-mix-8561dd4"; T = "v0.9.10-preview-unsloth.1-slim-deab12e381c0"
    sh(f"curl -sSfL https://github.com/unslothai/llama.cpp/releases/download/{LT}/app-{LT}-linux-x64-cuda12-older.tar.gz -o ll.tgz; mkdir -p ll sbase snew; tar xzf ll.tgz -C ll; curl -sSfL {R}{T}/audio-{T}-bin-ubuntu-x64-slim.tar.gz | tar xz -C sbase; tar xJf long-slim.tar.xz -C snew")
    top = next(H.glob("ll/**/libggml-base*")).parent
    for a, b in (("sbase", "cbase"), ("snew", "cnew")):
        src = next((H / a).rglob("audiocpp_server")).parent
        sh(f"mkdir -p {b}; cp -a {top}/. {b}/; cp -a {src}/. {b}/; ls {b} | tr '\\n' ' '")
    e = {"LD_LIBRARY_PATH": ":".join([*map(str, pathlib.Path("/usr").glob("local/lib/python3*/dist-packages/nvidia/*/lib")), "/usr/local/cuda/lib64", "/usr/lib64-nvidia", os.environ.get("LD_LIBRARY_PATH", "")])}
    run("cbase", "cbase", "cuda", ALL, **e); run("cnew", "cnew", "cuda", ALL, **e); cmp("cbase", "cnew")
if part == "probe":
    T = {"STEPS": "6", "TURNS": "1"}; C = "irodori:20,clone:5:10,clone:5:20,pocket:30,pocket:40,pocket:60"; O = "irodori_tts_v5.codec_encode_%s_steps=%d"
    run("pbase", V, "cpu", C, **T); run("pnew", "new", "cpu", C, **T); cmp("pbase", "pnew")
    for lab, c, o in (("e0", 0, 8), ("e16", 192, 16), ("e32", 192, 32), ("e100", 100, 8)): run(lab, "new", "cpu", "irodori:20,clone:5:20", O % ("chunk", c), O % ("overlap", o), **T); cmp("pbase", lab)
if part in ("pcpu", "pvk"):
    be = "cpu" if part == "pcpu" else "vulkan"; T = {"STEPS": "4", "TURNS": "1"}; C = "irodori:25,irodori:30,irodori:40" if be == "cpu" else "irodori:25,irodori:28,irodori:30"; D = "irodori_tts_v5.codec_decode_%s_steps=%d"
    run("whole", V, be, C, **T)
    for lab, c, o in (("o8", 192, 8), ("o16", 192, 16), ("o40", 192, 40), ("c250", 250, 8)): run(lab, "new", be, C, D % ("chunk", c), D % ("overlap", o), **T); cmp("whole", lab)
    cmp("o8", "o16"); cmp("o16", "o40")
if part in ("mcpu", "pvk"):   # PocketTTS: whole clip, blocks of 125 frames, blocks of one frame, in both builds
    be = "cpu" if part == "mcpu" else "vulkan"; T = {"TURNS": "1"}; C = "pocket:10,pocket:20,pocket:30"
    for lab, pkg in (("mbase", V), ("mnew", "new")): run(lab, pkg, be, C, **T); run(lab + "1", pkg, be, C, "pocket_tts.use_full_mimi=false", **T)
    for a, b in (("mbase1", "mnew1"), ("mbase", "mbase1"), ("mnew", "mnew1"), ("mbase", "mnew")): cmp(a, b)
if part == "cpu":
    C = "pocket:5,pocket:10,pocket:20,pocket:60,irodori:5,irodori:20,clone:5:20"
    run("pbase", V, "cpu", C); run("pnew", "new", "cpu", C); cmp("pbase", "pnew")
sh("tar czf test_out.tar.gz --exclude='*.wav' out; grep -h 'buffer_mb' out/new.*.log | sort | uniq -c | sort -rn | head -20")
