"""longclip.py PACKAGE(.zip/.tar.gz url, file or folder) WORK OUT BACKEND CASES [--set name=value]... : speech of several lengths with audio.cpp's server. Standard library only, everything in WORK and OUT.
CASES: comma list of MODEL:SECONDS[:REF], MODEL = pocket | irodori | clone"""
import array, base64, ctypes, ctypes.util, hashlib, io, json, math, os, pathlib, re, shutil, socket, struct, subprocess, sys, tarfile, threading, time, urllib.error, urllib.request, wave, zipfile
A = sys.argv[1:]; SET = [A[i + 1] for i, x in enumerate(A) if x == "--set"]; P, W, O, B, C = A[:5]; W, O = pathlib.Path(W).resolve(), pathlib.Path(O).resolve(); W.mkdir(parents=True, exist_ok=True); O.mkdir(parents=True, exist_ok=True); LABEL = next((A[i + 1] for i, x in enumerate(A) if x == "--label"), "run")
T0 = time.time(); say = lambda *a: print(f"[{time.time() - T0:5.0f}s]", *a, flush=True); WIN = os.name == "nt"
HF = "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/"
MODELS = {"pocket": ("pocket_tts", "tts", ["PocketTTS-GGUF/english/pocket-tts-english-q8_0.gguf", "PocketTTS-GGUF/english/embeddings/alba.safetensors"]),
          "irodori": ("irodori_tts_v5", "tts", ["Irodori-TTS-v5-Small-GGUF/irodori-tts-v5-small-q8_0.gguf"])}
MODELS["clone"] = MODELS["irodori"]
MODELS["fish"] = ("fish_audio", "tts", ["Fish-Audio-S2-Pro-GGUF/fish-audio-s2-pro-q8_0.gguf"]); MODELS["ace"] = ("ace_step", "gen", ["ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf"]); MODELS["audiosr"] = ("audiosr", "s2s", ["AudioSR-GGUF/audiosr-basic-f32.gguf"])


def get(url, to):
    if to.exists(): return to
    to.parent.mkdir(parents=True, exist_ok=True); t = time.time(); part = to.with_name(to.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8"}), timeout=120) as r, open(part, "wb") as f: shutil.copyfileobj(r, f, 1 << 22)
    part.replace(to); say("got", to.name, to.stat().st_size >> 20, "MiB", round(time.time() - t), "s"); return to


def limits():
    """What the Vulkan driver allows: read from the driver itself."""
    try:
        vk = ctypes.CDLL("vulkan-1.dll" if WIN else "libvulkan.so.1"); inst = ctypes.c_void_p()
        app = (ctypes.c_char * 48)(); struct.pack_into("<I", app, 0, 0); struct.pack_into("<I", app, 44, (1 << 22) | (3 << 12))
        info = (ctypes.c_char * 64)(); struct.pack_into("<I", info, 0, 1); struct.pack_into("<Q", info, 24, ctypes.addressof(app))
        if vk.vkCreateInstance(info, None, ctypes.byref(inst)): return say("LIMITS no instance")
        n = ctypes.c_uint32(); vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), None); devs = (ctypes.c_void_p * n.value)(); vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), devs)
        for d in devs:
            m4 = (ctypes.c_char * 32)(); struct.pack_into("<I", m4, 0, 1000413001)
            m3 = (ctypes.c_char * 32)(); struct.pack_into("<I", m3, 0, 1000168000); struct.pack_into("<Q", m3, 8, ctypes.addressof(m4))
            p = (ctypes.c_char * 2048)(); struct.pack_into("<I", p, 0, 1000059001); struct.pack_into("<Q", p, 8, ctypes.addressof(m3))
            vk.vkGetPhysicalDeviceProperties2(ctypes.c_void_p(d), p)
            api, drv = struct.unpack_from("<II", p, 16); name = bytes(p[36:292]).split(b"\0")[0].decode(); lim = 16 + 296 if False else 16 + 20 + 256 + 16
            lim = (lim + 7) // 8 * 8; L = struct.unpack_from("<8I", p, lim)
            say("LIMITS", name, "| api", f"{api >> 22}.{api >> 12 & 1023}.{api & 4095}", "driver", hex(drv), "| maxImageDimension1D", L[0], "maxUniformBufferRange", L[6], "maxStorageBufferRange", L[7], "maxMemoryAllocationSize", struct.unpack_from("<Q", m3, 24)[0], "maxBufferSize", struct.unpack_from("<Q", m4, 16)[0])
    except Exception as e: say("LIMITS failed", repr(e))


if B == "vulkan": limits()
p = pathlib.Path(P).resolve() if "//" not in P else pathlib.Path(P)
if not p.is_dir():
    f = get(P, W / P.split("/")[-1]) if "://" in P else p; p = W / (f.name + ".d")
    if not p.exists():
        if f.name.endswith(".zip"): zipfile.ZipFile(f).extractall(p)
        else: tarfile.open(f).extractall(p)
exe = next(x for x in p.rglob("audiocpp_server" + (".exe" if WIN else "")) if x.is_file())
if not WIN: [os.chmod(x, 0o755) for x in exe.parent.iterdir() if x.is_file()]
env = dict(os.environ); env["LD_LIBRARY_PATH"] = ":".join([str(exe.parent)] + env.get("LD_LIBRARY_PATH", "").split(":"))
say("VERSION", subprocess.run([str(exe), "--version"], capture_output=True, text=True, env=env).stdout.strip().replace("\n", " | ")[:300])


def sound(d):
    """the WAV of an answer: as it is, or base64 somewhere in JSON"""
    if d[:4] == b"RIFF": return d
    def find(x):
        if isinstance(x, str) and len(x) > 1000:
            b = base64.b64decode(x.split(",", 1)[-1]); return b if b[:4] == b"RIFF" else None
        for y in x.values() if isinstance(x, dict) else x if isinstance(x, list) else ():
            if (b := find(y)): return b
    return find(json.loads(d)) or sys.exit("no sound in " + repr(d[:300]))


class Peak:
    """highest memory of the server (and of the card), 10 times a second"""
    def __init__(s, pid): s.pid, s.ram, s.card, s.on = pid, 0, 0, True; s.q = None; threading.Thread(target=s.run, daemon=True).start()
    def run(s):
        if not WIN and B != "cpu" and shutil.which("nvidia-smi"):
            s.q = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "50"], stdout=subprocess.PIPE, text=True); threading.Thread(target=lambda: [setattr(s, "card", max(s.card, int(l))) for l in s.q.stdout if l.strip().isdigit()], daemon=True).start()
        elif not WIN and B != "cpu": threading.Thread(target=s.amd, daemon=True).start()
        while s.on and not WIN:
            try: s.ram = max(s.ram, int(re.search(r"VmRSS:\s+(\d+)", open(f"/proc/{s.pid}/status").read())[1]) >> 10)
            except Exception: pass
            time.sleep(.05)
    def amd(s):
        f = [x for x in pathlib.Path("/sys/class/drm").glob("card*/device/mem_info_*_used") if "vis_vram" not in x.name]
        while s.on and f: s.card = max(s.card, sum(int(x.read_text()) for x in f) >> 20); time.sleep(.02)
    def clear(s): s.ram = s.card = 0
    def stop(s): s.on = False; s.q and s.q.kill()


def start(name):
    fam, task, files = MODELS[name]; paths = [get(HF + f, W / "models" / f) for f in files]
    so = dict(x.split("=", 1) for x in SET if x.startswith(fam + "."))
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cfg = W / f"{name}.json"; cfg.write_text(json.dumps({"host": "127.0.0.1", "port": port, "backend": B, "lazy_load": False, "max_loaded_models": 1, "busy_timeout_ms": 0, "models": [{"id": "m", "family": fam, "path": str(paths[0]), "task": task, "mode": "offline", **({"session_options": so} if so else {})}]}))
    log = O / f"{LABEL}.{name}.server.log"; q = subprocess.Popen([str(exe), "--config", str(cfg), "--no-ui", "--log", "--threads", str(min(8, os.cpu_count()))], stdout=open(log, "wb"), stderr=subprocess.STDOUT, env=env, cwd=str(W))
    for _ in range(600):
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); return q, port, log, Peak(q.pid)
        except Exception: pass
        if q.poll() is not None: break
        time.sleep(.5)
    say("SERVER did not start", name, q.poll(), log.read_text(errors="replace")[-1500:]); q.poll() is None and q.kill(); return None


WORDS = "the river runs past the old mill and under the stone bridge where children throw small sticks into the slow green water and watch them drift away toward the quiet village below the hill".split()
JA = "今日はとても良い天気です。公園を散歩して、美味しいコーヒーを飲みました。それから図書館に行って、古い本をゆっくり読みました。"
cur = None; srv = None; bad = 0; done = []
for case in C.split(","):
    name, sec = case.split(":")[:2]; sec = float(sec)
    if name != cur or srv is None or srv[0].poll() is not None:
        if srv: srv[3].stop(); srv[0].kill(); srv[0].wait()
        srv = start(name); cur = name
        if not srv: bad = 1; continue
    q, port, log, peak = srv; at = log.stat().st_size
    if name == "pocket": body = {"model": "m", "input": " ".join((WORDS * 40)[:int(sec * 3)]) + ".", "voice": "alba", "seed": "42", "options": {"text_chunk_tokens": "4000"}}
    else: body = {"model": "m", "input": JA * max(1, round(sec / 12)), "seed": "42", "options": {"duration_sec": str(sec), "trim_tail": "false", "language": "ja"}}
    if name == "clone": body["voice_ref"] = str(O / f"{LABEL}.irodori_{case.split(':')[2]}.wav"); body["options"]["reference_duration_sec"] = case.split(":")[2]
    path = "/v1/audio/speech"
    if os.environ.get("STEPS") and name in ("irodori", "clone"): body["options"]["num_inference_steps"] = os.environ["STEPS"]
    if name == "fish": body = {"model": "m", "input": " ".join((WORDS * 40)[:int(sec * 3)]) + ".", "seed": "42", "options": {"text_chunk_size": "4000", "max_tokens": "1024"}}
    if name == "ace": path = "/v1/tasks/run"; body = {"model": "m", "text": "calm piano and soft strings, slow, warm", "seed": "42", "options": {"duration_sec": str(sec), "lyrics": "[instrumental]"}}
    if name == "audiosr":   # the named clip of this run, cut to SECONDS
        path = "/v1/tasks/run"; w = wave.open(str(O / f"{LABEL}.{case.split(':')[2]}.wav")); cut = O / f"{LABEL}.in.src"; v = wave.open(str(cut), "wb"); v.setparams(w.getparams()); v.writeframes(w.readframes(int(sec * w.getframerate()))); v.close(); cut = cut.replace(W / f"{LABEL}_src.wav"); body = {"model": "m", "audio": str(cut), "seed": "42", "options": {"num_inference_steps": "10"}}
    for turn in range(int(os.environ.get("TURNS", 2))):
        peak.clear(); t = time.time()
        try: d = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800).read(); d = sound(d); err = None
        except urllib.error.HTTPError as e: err = f"HTTP {e.code} " + e.read().decode("utf8", "replace")[:600]
        except Exception as e: err = repr(e)
        s = time.time() - t; txt = log.read_bytes()[at:].decode("utf8", "replace"); dec = re.findall(r"(?:audio_decode_ms|codec_decode_ms|codec\.decode_ms)\D*([\d.]+)", txt)
        if err: say("FAILED", LABEL, B, case, "turn", turn, round(s, 2), "s", err.replace("\n", " ")); bad = 1; break
        f = O / f"{LABEL}.{name}_{case.split(':', 1)[1].replace(':', '_')}.wav"; f.write_bytes(d); w = wave.open(io.BytesIO(d)); x = array.array("h", w.readframes(w.getnframes()))
        say("OK", LABEL, B, case, "turn", turn, "| audio", round(w.getnframes() / w.getframerate(), 2), "s | took", round(s, 2), "s | decode ms", dec[-1:] or "?", "| card", peak.card, "MiB RAM", peak.ram, "MiB | rms", round(math.sqrt(sum(v * v for v in x) / max(1, len(x))) / 32768, 4), "|", hashlib.sha256(x.tobytes()).hexdigest()[:12])
if srv: srv[3].stop(); srv[0].kill()
say("DONE", LABEL, B, "failed" if bad else "all ok")
