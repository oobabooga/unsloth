#!/usr/bin/env python3
"""Slim audio.cpp, the real packages, on this PC. Own folder only; no Studio is touched.

    python slim_pc.py setup   --backend cuda|vulkan|rocm   llama.cpp + today's package + Studio's branch + models
    python slim_pc.py install --backend ...                Studio's real installer: full, then slim, again, offline, refused
    python slim_pc.py run     --backend ...                today's package and the slim one in turns: speech, writing, music
    python slim_pc.py report

pkg/ beside this script holds the slim zip of this PC, audio-cpp-prebuilt-manifest.json and audio-cpp-prebuilt-sha256.json.
"""
import argparse, base64, difflib, http.client, importlib.util, io, json, os, pathlib, platform, re, shutil, socket, statistics, subprocess, sys, tarfile, time, urllib.error, urllib.request, wave, zipfile

B = pathlib.Path(__file__).resolve().parent
WIN = os.name == "nt"
ARM = platform.machine().lower() in ("arm64", "aarch64")
LLAMA, FULL = "b13683-mix-5be9c23", "v0.9.9-unsloth.2"
TREE = "3d9da090dcc9cb5807025abdae4d9eca52902498"
SLIM = f"{FULL}-slim-{TREE[:12]}"
GH = "https://github.com/unslothai/"
EXE = ".exe" if WIN else ""
O, X, C = ("windows", "zip", "arm64" if ARM else "x64") if WIN else ("linux", "tar.gz", "arm64" if ARM else "x64")
HOME = B / "home"  # stands for the Studio home: home/llama.cpp and home/audio.cpp
MODELS = {
    "kokoro": ("kokoro_tts", "tts", "audio-cpp/audio.cpp-gguf", "Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf"),
    "moonshine": ("moonshine_asr", "asr", "audio-cpp/audio.cpp-gguf", "Moonshine-Streaming-GGUF/moonshine-streaming-small-q8_0.gguf"),
    "audio8": ("audio8_tts", "tts", "audio-cpp/Audio8-TTS-Realistic-0.6b-GGUF", "audio8-tts-realistic-0.6b-q8_0.gguf"),
    "ace_step": ("ace_step", "gen", "audio-cpp/audio.cpp-gguf", "ACE-Step1.5-GGUF/turbo/ace-step-1.5-turbo-q8_0.gguf"),
}
TEXT = "The sloth is sleeping in a green tree. It wakes up slowly, looks at the morning sun, and goes back to sleep."
LYRICS = "[verse]\nMorning light is on the hill\nEverything is calm and still\n[chorus]\nStay with me a little while\nWalking slowly, mile by mile"
MUSIC = {"text": "calm piano and soft strings, slow, warm", "lyrics": LYRICS, "duration_seconds": 10, "seed": 42}


def say(step, **k):
    line = json.dumps({"step": step, "time": time.strftime("%H:%M:%S"), **k}, ensure_ascii=False)
    print("RESULT", line, flush=True)
    with open(B / "results.jsonl", "a", encoding="utf-8") as f: f.write(line + "\n")


def fetch(url):
    f = B / "dl" / url.rsplit("/", 1)[1]
    if not f.exists():
        f.parent.mkdir(exist_ok=True); print("download", f.name, flush=True)
        with urllib.request.urlopen(url) as r, open(f"{f}.part", "wb") as o: shutil.copyfileobj(r, o)
        os.replace(f"{f}.part", f)
    return f


def unpack(f, to):
    if to.exists(): return
    tmp = pathlib.Path(f"{to}.tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    if f.name.endswith(".zip"): zipfile.ZipFile(f).extractall(tmp)
    else:
        t = tarfile.open(f); t.extractall(tmp, filter="data")
    tmp.rename(to)


def setup(a):
    # Studio's own installer lays llama.cpp out, so the pairing reads a real install record.
    if not (B / "src").exists(): subprocess.run(["git", "clone", "-q", "--filter=blob:none", "-b", "audio-cpp-slim-package", GH + "unsloth.git", str(B / "src")], check=True)
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(HOME)}
    env.pop("GH_TOKEN", None)
    cmd = [sys.executable, str(B / "src/studio/install_llama_prebuilt.py"), "--install-dir", str(HOME / "llama.cpp"), "--published-repo", "unslothai/llama.cpp", "--published-release-tag", LLAMA, "--llama-tag", "latest", "--llama-backend", a.backend, *a.llama_args.split()]
    print("$", *cmd, flush=True); r = subprocess.run(cmd, env=env); say("llama.cpp installed", rc=r.returncode)
    from huggingface_hub import hf_hub_download
    for m in MODELS.values(): hf_hub_download(m[2], m[3], local_dir=B / "models")
    say("setup done", slim=[p.name for p in (B / "pkg").iterdir()])


INSTALLER = r'''
import importlib.util, os, pathlib, sys, urllib.error, urllib.request
P = pathlib.Path(sys.argv.pop(1)); ST = pathlib.Path(sys.argv.pop(1)); sys.path.insert(0, str(ST))
s = importlib.util.spec_from_file_location("install_audio_cpp_prebuilt", ST / "install_audio_cpp_prebuilt.py"); M = importlib.util.module_from_spec(s); sys.modules[s.name] = M; s.loader.exec_module(M)
real, asked = M.core._URL_OPENER if hasattr(M.core, "_URL_OPENER") else M._OPS._URL_OPENER, []
class Opener:
    def open(self, req, timeout = None, **k):
        url = req if isinstance(req, str) else req.full_url; asked.append(url)
        if os.environ.get("PC_OFFLINE"): raise urllib.error.URLError("network is unreachable")
        if "-slim-" in url:
            f = P / url.rsplit("/", 1)[1]
            if os.environ.get("PC_NO_SLIM") or not f.is_file(): raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return urllib.request.urlopen(f.as_uri())
        return real.open(req, timeout = timeout, **k)
    def __getattr__(self, n): return getattr(real, n)
for m in (M.core, M): setattr(m, "_URL_OPENER", Opener())
rc = M.main(); print("REQUESTS", len(asked), *[u.rsplit("/", 2)[-2] + "/" + u.rsplit("/", 1)[1] for u in asked if "/releases/" in u][:8]); sys.exit(rc)
'''


def installer(name, a, **extra):
    (B / "installer.py").write_text(INSTALLER, encoding="utf-8")
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(HOME), **extra}; env.pop("GH_TOKEN", None)
    t = time.time(); r = subprocess.run([sys.executable, str(B / "installer.py"), str(B / "pkg"), str(B / "src/studio"), "--install-dir", str(HOME / "audio.cpp")], env=env, capture_output=True, text=True, errors="replace")
    rec = {}
    for p in (HOME / "audio.cpp").glob("*PREBUILT_INFO.json"): rec = json.loads(p.read_text(encoding="utf-8"))
    size = lambda d: round(sum(os.lstat(q).st_size for q in d.rglob("*") if q.is_file()) / 1e6) if d.is_dir() else 0
    say(name, rc=r.returncode, seconds=round(time.time() - t, 1), kind=rec.get("install_kind", "full"), backend=rec.get("backend"), asset=rec.get("asset"), folder_mb=size(HOME / "audio.cpp"), full_beside_mb=size(HOME / "audio.cpp/full"), out=[l for l in (r.stdout + r.stderr).splitlines() if l.startswith(("audio.cpp", "error", "REQUESTS"))][-7:])
    return rec


def server(kind):
    root = HOME / "audio.cpp" / ("full" if kind == "full" else "")
    return next(p for p in root.rglob("audiocpp_server" + EXE) if kind == "full" or "full" not in p.relative_to(root).parts)


def install(a):
    shutil.rmtree(HOME / "audio.cpp", ignore_errors=True)
    installer("1 today: no slim release", a, PC_NO_SLIM="1")
    installer("2 slim is there", a)
    installer("3 again: nothing to do", a)
    installer("4 offline", a, PC_OFFLINE="1")
    for k in ("slim", "full"):
        try: s = server(k)
        except StopIteration: say(f"5 {k} server", missing=True); continue
        for arg in ("--version", "--list-devices"):
            try: r = subprocess.run([str(s), arg], capture_output=True, text=True, errors="replace", cwd=s.parent, timeout=120); say(f"5 {k} {arg}", rc=r.returncode, out=(r.stdout + r.stderr)[-700:])
            except OSError as e: say(f"5 {k} {arg}", error=repr(e))


def ask(port, method, path, body=None, ct="application/json"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3000); c.request(method, path, body, {"Content-Type": ct}); r = c.getresponse(); return r.status, r.read()


def wav_of(d):
    if d[:4] == b"RIFF": return d
    def find(o):
        for v in (o.values() if isinstance(o, dict) else o if isinstance(o, list) else ()):
            if isinstance(v, str) and len(v) > 1000:
                try: b = base64.b64decode(v)
                except Exception: continue
                if b[:4] == b"RIFF": return b
            r = find(v)
            if r: return r
    return find(json.loads(d))


def to16k(w, to):
    import numpy as np
    x = wave.open(io.BytesIO(w)); a = np.frombuffer(x.readframes(x.getnframes()), np.int16).reshape(-1, x.getnchannels()).mean(1); n = int(len(a) * 16000 / x.getframerate())
    b = np.interp(np.arange(n) * x.getframerate() / 16000, np.arange(len(a)), a).astype(np.int16)
    o = wave.open(str(to), "wb"); o.setnchannels(1); o.setsampwidth(2); o.setframerate(16000); o.writeframes(b.tobytes()); o.close()


def words(t): return re.sub(r"[^a-z ]", "", (t or "").lower()).split()


class Server:
    def __init__(self, arm, m, backend):
        self.exe = server("full" if arm == "full" else "slim"); fam, task, _, f = MODELS[m]
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close(); out = B / "out"; out.mkdir(exist_ok=True)
        c = out / f"{arm}_{m}.json"; c.write_text(json.dumps({"host": "127.0.0.1", "port": self.port, "backend": backend, "lazy_load": False, "max_loaded_models": 1, "busy_timeout_ms": 0, "models": [{"id": "m", "family": fam, "path": str(B / "models" / f), "task": task, "mode": "offline"}]}))
        self.log = out / f"{arm}_{m}.log"; t = time.time()
        self.p = subprocess.Popen([str(self.exe), "--config", str(c), "--no-ui"], stdout=open(self.log, "w"), stderr=subprocess.STDOUT, cwd=self.exe.parent)
        self.ok = False
        while self.p.poll() is None and time.time() - t < 900 and not self.ok:
            try: self.ok = ask(self.port, "GET", "/health")[0] == 200
            except OSError: time.sleep(0.05)
        self.load_s = round(time.time() - t, 2)

    def close(self): self.p.terminate(); self.p.wait(30)

    def tail(self): return self.log.read_text(encoding="utf-8", errors="replace")[-600:]


def hear(arm, backend, wav):
    s = Server(arm, "moonshine", backend)
    try:
        q = "xBOUNDx"; body = f'--{q}\r\nContent-Disposition: form-data; name="model"\r\n\r\nm\r\n--{q}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + wav.read_bytes() + f"\r\n--{q}--\r\n".encode()
        st, d = ask(s.port, "POST", "/v1/audio/transcriptions", body, "multipart/form-data; boundary=" + q); return json.loads(d).get("text") if st == 200 else f"HTTP {st} {d[:200]!r}"
    finally: s.close()


def run(a):
    slim_b = {"rocm": "hip"}.get(a.backend, a.backend); full_b = {"rocm": "vulkan"}.get(a.backend, a.backend)
    for m in a.models.split(","):
        for rnd in (1, 2):
            for arm, be in (("full", full_b), ("slim", slim_b)):
                s = Server(arm, m, be); times, err, sec, w = [], None, None, None
                try:
                    if not s.ok: err = f"no start, code {s.p.poll()}: {s.tail()}"
                    for i in range(a.runs + 1 if s.ok else 0):
                        t = time.time(); task = MODELS[m][1]
                        if task == "asr":
                            q = "xBOUNDx"; body = f'--{q}\r\nContent-Disposition: form-data; name="model"\r\n\r\nm\r\n--{q}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode() + (B / "speech.wav").read_bytes() + f"\r\n--{q}--\r\n".encode()
                            st, d = ask(s.port, "POST", "/v1/audio/transcriptions", body, "multipart/form-data; boundary=" + q)
                        elif task == "tts": st, d = ask(s.port, "POST", "/v1/audio/speech", json.dumps({"model": "m", "input": TEXT, "seed": 42}).encode())
                        else: st, d = ask(s.port, "POST", "/v1/tasks/run", json.dumps({"model": "m", "request": MUSIC}).encode())
                        times.append(round(time.time() - t, 3))
                        if st != 200: err = f"HTTP {st} {d[:300]!r}"; break
                        if task == "asr": text = json.loads(d).get("text")
                        else: w = wav_of(d); x = wave.open(io.BytesIO(w)); sec = round(x.getnframes() / x.getframerate(), 2)
                except OSError as e: err = f"{e!r} {s.tail()}"
                finally: s.close()
                r = {"arm": arm, "model": m, "round": rnd, "backend": be, "load_s": s.load_s, "first_s": times[:1], "runs_s": times[1:], "audio_s": sec, "error": err}
                if w:
                    f = B / "out" / f"{arm}_{m}_{rnd}.wav"; f.write_bytes(w)
                    import numpy as np
                    x = wave.open(io.BytesIO(w)); z = np.frombuffer(x.readframes(x.getnframes()), np.int16) / 32768; r["loudness"] = round(float((z ** 2).mean() ** 0.5), 4); r["finite_peak"] = round(float(abs(z).max()), 3)
                    if MODELS[m][1] == "tts":
                        to16k(w, B / "out" / "h.wav"); heard = hear("full", full_b, B / "out" / "h.wav"); r["words_right"] = round(difflib.SequenceMatcher(None, words(TEXT), words(heard)).ratio(), 3); r["heard"] = heard
                        if m == "kokoro" and not (B / "speech.wav").exists(): to16k(w, B / "speech.wav")
                elif not err: r["words_right"] = round(difflib.SequenceMatcher(None, words(TEXT), words(text)).ratio(), 3); r["heard"] = text
                say("run", **r)


def report(a):
    R = [json.loads(l) for l in open(B / "results.jsonl", encoding="utf-8")]
    print("| step | rc | s | package | backend | folder MB | full beside MB |\n|---|---|---|---|---|---|---|")
    for r in R:
        if "asset" in r: print(f"| {r['step']} | {r['rc']} | {r['seconds']} | {r['kind']}: {r['asset']} | {r['backend']} | {r['folder_mb']} | {r['full_beside_mb']} |")
    print("\n| model | today s | slim s | slim / today | words right today / slim | length s | loudness | error |\n|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        g = {k: [r for r in R if r["step"] == "run" and r["model"] == m and r["arm"] == k] for k in ("full", "slim")}; t = {k: [x for r in v for x in r["runs_s"]] for k, v in g.items()}
        if not any(g.values()): continue
        md = lambda k: statistics.median(t[k]) if t[k] else float("nan"); j = lambda f: " / ".join(str(sorted({r.get(f) for r in g[k]}, key=str)) for k in ("full", "slim"))
        print(f"| {m} | {md('full'):.2f} | {md('slim'):.2f} | {md('slim') / md('full'):.2f} | {j('words_right')} | {j('audio_s')} | {j('loudness')} | {[r['error'][:160] for v in g.values() for r in v if r['error']][:2]} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("step", choices=["setup", "install", "run", "report"]); p.add_argument("--backend", default="cuda", choices=["cuda", "vulkan", "rocm"])
    p.add_argument("--models", default=",".join(MODELS)); p.add_argument("--runs", type=int, default=3); p.add_argument("--llama-args", default=""); a = p.parse_args(); globals()[a.step](a)
