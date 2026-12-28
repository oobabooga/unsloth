# SPDX-License-Identifier: AGPL-3.0-only
"""cand_use.py LABEL OUT.json [--tag T] : uses the installed Studio as a person would (standard library only; run it with Studio's own Python): versions, start, sign in, one real model on the card, a text answer, a picture answer.
UNSLOTH_HOME or ~/.unsloth is the install. Exit 0 = all right."""
import base64, json, os, re, secrets, struct, subprocess, sys, time, urllib.error, urllib.request, zlib
LABEL, OUT = sys.argv[1:3]; TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""; VER = sys.argv[sys.argv.index("--version") + 1] if "--version" in sys.argv else ""; WIN = os.name == "nt"; X = ".exe" if WIN else ""
U = os.environ.get("UNSLOTH_HOME") or os.path.join(os.path.expanduser("~"), ".unsloth"); PORT = int(os.environ.get("CAND_PORT", "18947")); B = "http://127.0.0.1:%d" % PORT; TOK = None; bad = []; R = {}
NOCARD = "--no-card" in sys.argv; REPO, VAR = "unsloth/Qwen3.5-%s-GGUF" % ("2B" if NOCARD else "4B"), "UD-Q4_K_XL"; PWF = os.path.join(U, "cand_password.txt")
def step(n, ok, **k):
    R[n] = {"ok": bool(ok), **k}; ok or bad.append(n); print(LABEL, "PASS" if ok else "FAIL", n, json.dumps(k, default=str, ensure_ascii=True)[:1500], flush=True); json.dump({"bad": bad, "steps": R}, open(OUT, "w"), indent=1, default=str); return ok
def call(path, body=None, t=120):
    h = {"Authorization": "Bearer " + TOK} if TOK else {}; raw = None
    if body is not None: raw = json.dumps(body).encode(); h["Content-Type"] = "application/json"
    try:
        with urllib.request.urlopen(urllib.request.Request(B + path, data=raw, headers=h), timeout=t) as r: return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e: return e.code, e.read().decode(errors="replace")[:800]
    except Exception as e: return 0, repr(e)[:300]
def out(*c, t=180):
    try: r = subprocess.run(c, capture_output=True, text=True, errors="replace", timeout=t); return (r.stdout + r.stderr).strip()
    except Exception as e: return repr(e)[:200]
def find(*names):
    for r in (U, os.path.join(U, "studio")):
        for n in names:
            p = os.path.join(r, *n.split("/"))
            if os.path.exists(p): return p
def info(d, f):
    p = find(d + "/" + f)
    try: j = json.load(open(p, encoding="utf-8")); return {k: j.get(k) for k in ("release_tag", "asset", "requires_llama_tag", "paired_llama_tag") if j.get(k)}
    except Exception as e: return {"none": repr(e)[:80]}
def png():
    w, h = 480, 240; q = bytearray()
    for y in range(h):
        q.append(0)
        for x in range(w): q += bytes((220, 20, 20) if (x - 120) ** 2 + (y - 120) ** 2 < 6400 else (20, 60, 220) if 290 < x < 430 and 50 < y < 190 else (255, 255, 255))
    c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(bytes(q), 6)) + c(b"IEND", b"")).decode()
def used():
    v = re.findall(r"^\s*(\d+)", out("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"), re.M); return int(v[0]) if v else -1
def onlog():   # what llama.cpp itself says about the place of the weights, from the newest log of Studio
    import glob
    g = sorted(sum((glob.glob(os.path.join(U, *q, "logs", "llama-server", "llama-*.log")) for q in ((), ("studio",))), []), key=os.path.getmtime)
    return sorted(set(re.findall(r"(\w+) model buffer size\s*=\s*([\d.]+) MiB", open(g[-1], encoding="utf-8", errors="replace").read()))) if g else []
EXE = find("studio/bin/unsloth" + X, "bin/unsloth" + X, "studio/unsloth_studio/%s/unsloth%s" % ("Scripts" if WIN else "bin", X), "unsloth_studio/%s/unsloth%s" % ("Scripts" if WIN else "bin", X))
srv = find("llama.cpp/build/bin/Release/llama-server.exe" if WIN else "llama.cpp/build/bin/llama-server"); m = info("llama.cpp", "UNSLOTH_PREBUILT_INFO.json"); v = out(sys.executable, "-c", "import importlib.metadata as m\nfor p in ('unsloth','unsloth_zoo','torch','transformers'):\n  try: print(p, m.version(p), end='; ')\n  except Exception: print(p, None, end='; ')")
step("versions", EXE and srv and (not TAG or m.get("release_tag") == TAG) and (not VER or "unsloth %s;" % VER in v), packages=v, llama=m, llama_version=(re.search(r"build:? \d+, commit \w+", out(srv, "--version")) or [None])[0] if srv else None, whisper=info("whisper.cpp", "UNSLOTH_WHISPER_PREBUILT_INFO.json"), wanted=TAG, exe=EXE)
m0 = used(); log = open(OUT + ".server.log", "wb"); p = subprocess.Popen([EXE, "studio", "-H", "127.0.0.1", "-p", str(PORT)], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL); t = time.time(); s = 0; j = None
try:
    while time.time() - t < 600 and p.poll() is None:
        s, j = call("/api/health", t=5)
        if s == 200 and j.get("status") == "healthy": break
        time.sleep(1)
    if step("Studio starts", s == 200, seconds=round(time.time() - t), health=j):
        if os.path.exists(PWF): pw = open(PWF).read()
        else:
            o = open(find("studio/auth/.bootstrap_password", "auth/.bootstrap_password")).read().strip(); pw = "Cand-" + secrets.token_urlsafe(16); TOK = call("/api/auth/login", {"username": "unsloth", "password": o})[1]["access_token"]; call("/api/auth/change-password", {"current_password": o, "new_password": pw}); TOK = None; open(PWF, "w").write(pw)
        s, a = call("/api/auth/login", {"username": "unsloth", "password": pw}); TOK = a["access_token"] if s == 200 else None; step("sign in", TOK)
        try: page = urllib.request.urlopen(B + "/", timeout=60).read().decode(errors="replace")
        except Exception as e: page = repr(e)
        step("web page is there", "<script" in page, bytes=len(page))
        t = time.time(); s, j = call("/api/inference/load", {"model_path": REPO, "gguf_variant": VAR, "is_lora": False, "max_seq_length": 8192}, t=2400); m1 = used(); s2, st = call("/api/inference/status")
        step("model loads" if NOCARD else "model on the card", s == 200 and (NOCARD or m1 - m0 > 2500 or any(re.match('CUDA|ROCm|Vulkan', a) and float(b) > 2000 for a, b in onlog())), load=s, weights=onlog(), seconds=round(time.time() - t), card_MiB_before=m0, card_MiB_after=m1, reply=str(j)[:300] if s != 200 else "", status={k: st.get(k) for k in ("active_model", "gguf_variant", "context_length", "gpu_layers", "is_vision")} if s2 == 200 else st)
        def ask(content, n=400):
            t = time.time(); s, a = call("/v1/chat/completions", {"model": "default", "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": n, "stream": False, "enable_thinking": False}, t=900); return s, (a["choices"][0]["message"].get("content") or "") if s == 200 else str(a), round(time.time() - t, 1)
        s, a, z = ask("What is the capital of France? Answer with one word."); step("text answer", s == 200 and "Paris" in a, answer=a[:300], seconds=z)
        s, a, z = ask([{"type": "text", "text": "Name the two shapes in this picture, each with its colour, from left to right. One short sentence."}, {"type": "image_url", "image_url": {"url": png()}}]); l = a.lower(); step("picture answer", s == 200 and all(w in l for w in ("red", "circle", "blue", "square")), answer=a[:300], seconds=z)
        s, a, z = ask("Write the numbers from 1 to 60, separated by commas, nothing else.", 600); step("longer answer after the picture", s == 200 and "57" in a and "60" in a, answer=a[-80:], seconds=z)
finally:
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else: p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill()
    log.close(); L = open(OUT + ".server.log", encoding="utf-8", errors="replace").read(); K = re.split(r"(?=Traceback \(most recent)", L)[1:]; sac = [k for k in K if "Application Control policy" in k[:6000]]; step("no crash in the server log", len(sac) == len(K) and not re.search(r"Segmentation|core dumped|GGML_ASSERT", L), refused_by_Windows_Smart_App_Control=len(sac), tail=L[-600:] if bad else "", first=next((k[:1500] for k in K if k not in sac), ""))
print("CAND", LABEL, "FAIL %s" % bad if bad else "PASS", flush=True); sys.exit(bool(bad))
