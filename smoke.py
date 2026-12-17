"""Strata Qwen4 smoke test: main against the PR on one AMD machine, through Studio's own API."""
import glob, json, os, re, shutil, subprocess, sys, time, urllib.error, urllib.request, base64, struct, zlib
from pathlib import Path
import psutil

WORK, MAIN, PR = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
HOME, HF = WORK / "home", WORK / "hf"
REPO, BUILD, PORT = "unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ3_XXS", 8931
BASE, WIN = f"http://127.0.0.1:{PORT}", os.name == "nt"
NAME = f"Qwen4-35B-A3B-{BUILD}-00001-of-00002.gguf"
results, failed, proc, TOKEN = [], [], None, None

def say(*a): print(*a, flush = True)
def check(name, ok, detail = ""):
    results.append((name, ok, str(detail))); say(("PASS " if ok else "FAIL "), name, "|", detail)
    if not ok: failed.append(name)

def call(method, path, body = None, timeout = 3600):
    head = {"Content-Type": "application/json", **({"Authorization": "Bearer " + TOKEN} if TOKEN else {})}
    req = urllib.request.Request(BASE + path, method = method, headers = head, data = None if body is None else json.dumps(body).encode())
    try: return json.load(urllib.request.urlopen(req, timeout = timeout))
    except urllib.error.HTTPError as e: return {"http": e.code, "body": e.read().decode(errors = "replace")[:3000]}

def stop():
    global proc
    if proc is None: return
    tree = [*psutil.Process(proc.pid).children(recursive = True), psutil.Process(proc.pid)] if proc.poll() is None else []
    for p in tree:
        try: p.terminate()
        except psutil.Error: pass
    psutil.wait_procs(tree, timeout = 60); proc = None; time.sleep(3)

def start(src, label):
    global proc, TOKEN
    stop(); TOKEN = None
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(HOME), "HF_HOME": str(HF), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1"}
    for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"): env.pop(k, None)
    log = open(WORK / f"studio-{label}.log", "ab")
    proc = subprocess.Popen([sys.executable, str(src / "studio/backend/run.py"), "--api-only", "--host", "127.0.0.1", "--port", str(PORT)], cwd = src, env = env, stdout = log, stderr = log)
    for _ in range(150):
        time.sleep(2)
        if proc.poll() is not None: raise SystemExit(f"Studio exited {proc.returncode}:\n" + (WORK / f"studio-{label}.log").read_text(errors = "replace")[-3000:])
        try: urllib.request.urlopen(BASE + "/api/health", timeout = 5); break
        except Exception: pass
    time.sleep(4)
    login = lambda pw: call("POST", "/api/auth/login", {"username": "unsloth", "password": pw}).get("access_token")
    TOKEN = login("smoke-test-pass")
    if not TOKEN:
        boot = (HOME / "auth/.bootstrap_password").read_text().strip(); TOKEN = login(boot)
        TOKEN = call("POST", "/api/auth/change-password", {"current_password": boot, "new_password": "smoke-test-pass"})["access_token"]

def engine(): return next(e for e in call("GET", "/api/engines") if e["engine"] == "strata")
def install(expect):
    for _ in range(30):
        r = engine()["unsupported_reason"]
        if not r or "Checking" not in r: break
        time.sleep(2)
    say("platform", engine()["platform"], "reason", engine()["unsupported_reason"])
    out = call("POST", "/api/engines/strata/install")
    if "http" in out: say(out)
    while engine()["job"]["state"] == "running": time.sleep(4)
    e = engine(); check(f"Strata {expect} installs", e["installed_version"] == expect and e["job"]["state"] == "success", e["job"]["message"])
    if failed: say(json.dumps(e["job"])[-3000:])

def newest():
    logs = sorted(glob.glob(str(HOME / "logs/strata/*.log")), key = os.path.getmtime)
    return Path(logs[-1]) if logs else None
def log_text(): return newest().read_text(encoding = "utf-8", errors = "replace").replace("\r", "\n") if newest() else ""
def wrapper():
    for p in psutil.process_iter(["cmdline"]):
        c = p.info["cmdline"] or []
        if any(str(x).endswith(("strata_server.py", "strata_native_server.py")) for x in c): return [str(x) for x in c]
    return []
def opt(cmd, flag): return cmd[cmd.index(flag) + 1] if flag in cmd else None

def fetched():
    # Model files Strata wrote itself: downloads are its own regular files, unlike Studio's links or prepared files.
    total = 0
    for p in (HF / "hub" / ".unsloth-strata").rglob("*.gguf*"):
        if p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 and p.name.startswith(("Qwen4-35B-A3B-", "mmproj")):
            total += p.stat().st_size
    return total + sum(p.stat().st_size for p in (WORK / "strata-main-data").rglob("*.gguf*") if p.is_file() and p.name.startswith(("Qwen4-35B-A3B-", "mmproj")) and p.stat().st_nlink == 1) if (WORK / "strata-main-data").exists() else total

def load(label, context = 32768):
    before, t, start_bytes = newest(), time.time(), fetched()
    d = call("POST", "/api/inference/load", {"model_path": REPO, "gguf_variant": BUILD, "engine": "strata", "max_seq_length": context, "load_in_4bit": False})
    took = time.time() - t; time.sleep(6); ok = "http" not in d and "_deferred_error" not in d
    cmd, text = wrapper(), log_text() if newest() != before else ""
    need = round((fetched() - start_bytes) / 1e9, 1)
    info = dict(seconds = round(took), downloaded_gb = need, model_path = opt(cmd, "--model-path"), mtp = opt(cmd, "--mtp"), feed = (opt(cmd, "--feed") or "").split("/")[-2:-1], drafter = "draft layer loaded" in text, context = d.get("context_length"))
    check(f"{label}: load", ok, info)
    if not ok: say(json.dumps(d)[:3500]); say("\n".join([l for l in dict.fromkeys(text.splitlines()) if "%" not in l][-45:]))
    return info

def chat(content, **extra):
    d = call("POST", "/v1/chat/completions", {"model": REPO, "messages": [{"role": "user", "content": content}], "max_tokens": 1500, "temperature": 0, **extra})
    return (d.get("choices") or [{}])[0].get("message") or d
def answers(label):
    r = chat("What is the capital of France? Answer with one word."); check(f"{label}: chat", "paris" in str(r.get("content")).lower(), r.get("content", r))
def features(label):
    tool = {"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    r = chat("What is the weather in Paris? Use the tool.", tools = [tool]); check(f"{label}: tool call", "Paris" in json.dumps(r.get("tool_calls")), json.dumps(r)[:600])
    raw = b"".join(b"\0" + bytes((255, 0, 0)) * 256 for _ in range(256)); ch = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b))
    png = b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw)) + ch(b"IEND", b"")
    r = chat([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}, {"type": "text", "text": "What colour is this image? One word."}])
    check(f"{label}: image", "red" in str(r.get("content")).lower(), str(r.get("content", r))[:160])
def speed(label):
    rates = []
    for p in ("Write a 300 word story about a lighthouse.", "Write a Python class for an LRU cache with tests.", "Explain how TCP congestion control works."):
        seen = len(log_text()); chat(p, max_tokens = 400, chat_template_kwargs = {"enable_thinking": False}); time.sleep(2)
        for n, ms in re.findall(r"(\d+) generated in (\d+) ms", log_text()[seen:])[-1:]: rates.append((int(n), int(ms)))
    total = round(1000 * sum(n for n, _ in rates) / max(1, sum(t for _, t in rates)), 1); results.append((f"{label}: speed", True, f"{total} tok/s")); say("SPEED", label, total, rates)
def keep_engine_logs():
    out = WORK / "out"; out.mkdir(exist_ok = True)
    for p in [*HOME.glob("engines/strata/run/*/Strata/launch/*.engine.log"), *HOME.glob("engines/strata/env-*/state/**/launch/*.engine.log")]:
        shutil.copy(p, out / f"engine-{int(time.time())}-{p.parent.parent.parent.name}-{p.name}")
def unload(): keep_engine_logs(); call("POST", "/api/inference/unload", {"model_path": REPO}); time.sleep(4)

hub = HF / "hub"; data = hub / ".unsloth-strata"; folder = data / "models/qwen4-35b-a3b"
def links(): p = folder / NAME; return p.stat().st_nlink if p.exists() else 0
def blob():
    p = next((hub / "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots").glob(f"*/{BUILD}/{NAME}")); return p.resolve()
def digest(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(8 << 20), b""): h.update(c)
    return h.hexdigest()

try:
    from huggingface_hub import snapshot_download
    t = time.time(); snapshot_download(REPO, allow_patterns = [f"{BUILD}/*", "mmproj-BF16.gguf"], cache_dir = hub)
    original = digest(blob()); say(f"cached build ready in {time.time() - t:.0f} s, first shard {original[:12]}")
    check("the cache holds the current Hub shard", original.startswith("baf836c6"), original[:12])
    view = data / "files" / BUILD

    start(MAIN, "main"); install("0.2.28"); a = load("main")
    if a["context"]: answers("main"); features("main"); speed("main")
    unload(); stop()

    start(PR, "pr")
    b = load("PR, Strata already has the build")
    check("PR: a build Strata downloaded stays in its folder", b["model_path"] is None and b["downloaded_gb"] == 0, b)
    answers("PR, existing install"); features("PR, existing install"); unload()
    shutil.move(str(data), str(WORK / "strata-main-data"))

    c = load("PR first load")
    check("PR: Strata is given the cached files", c["model_path"] == str(view / NAME), c["model_path"])
    check("PR: nothing is downloaded again", c["downloaded_gb"] == 0, f"{c['downloaded_gb']} GB, main {a['downloaded_gb']} GB")
    kinds = sorted(f"{p.name}:{'symlink' if p.is_symlink() else 'hard link' if p.stat().st_nlink > 1 else 'copy'}" for p in view.iterdir())
    check("PR: the folder holds both shards and the picture reader as links", len(kinds) == 3 and not any(k.endswith("copy") for k in kinds), kinds)
    check("PR: the draft layer is requested and built", c["mtp"] == "on" and (data / "models/qwen4-35b-a3b/prepared" / BUILD / "mtp-rt/dense.bin").is_file(), c)
    answers("PR"); features("PR"); speed("PR"); unload()
    envs = list((HOME / "engines/strata").glob("env-*")); want = "install" if WIN else "share/strata/install"
    check("the prepared profile is where Studio looks", any((e / want / f"strata-qwen4-35b-a3b-{BUILD.lower()}.json").is_file() for e in envs), [str(p.relative_to(HOME)) for e in envs for p in e.rglob("strata-qwen4-*.json") if "install" in p.parts])
    d = load("PR reload"); check("PR: a reload keeps MTP on auto and downloads nothing", d["mtp"] == "auto" and d["downloaded_gb"] == 0, d); answers("PR reload"); unload()
    e = load("PR, another context length", 16384); check("PR: preparing again for a new context downloads nothing", e["downloaded_gb"] == 0, e); answers("PR, new context"); unload()
    check("the cached shard is unchanged", digest(blob()) == original)
except SystemExit as e: failed.append("setup"); say("STOPPED", e)
except Exception:
    import traceback
    failed.append("script"); traceback.print_exc()
finally:
    stop()
    table = "\n".join(["| check | result | detail |", "|---|---|---|"] + [f"| {n} | {'pass' if ok else '**FAIL**'} | {d[:220].replace('|', '/')} |" for n, ok, d in results])
    say("\n" + table)
    if os.environ.get("GITHUB_STEP_SUMMARY"): open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding = "utf-8").write(table + "\n")
    out = WORK / "out"; out.mkdir(exist_ok = True)
    for p in glob.glob(str(HOME / "logs/strata/*.log")): shutil.copy(p, out)
sys.exit(1 if failed else 0)
