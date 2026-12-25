"""chatprobe.py BACKEND_DIR OUT: tokens per second of a llama-server answer while an open Images page does its work beside it, in a second process.
arms: none = nothing, main = the page's imports as today (R24T_AHEAD=0), on = with the start checks and NO regard for chat (worst case)."""
import glob, io, json, os, socket, subprocess as sp, sys, tempfile, threading, time, urllib.request as U, zipfile
be, out = sys.argv[1:3]; work = os.path.join(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir(), "r24t_chat"); os.makedirs(work, exist_ok=True)
CHILD = '''
import os, sys, time, threading; sys.path.insert(0, os.environ["R24T_BE"]); t0 = time.time()
import logging; logging.basicConfig(level=20, stream=sys.stdout, format="%(relativeCreated)d %(message)s")
from core.inference import page_checks_ahead as p, page_read_ahead as r
from utils import torch_warmup as w
r._busy = lambda: ""; w._a_local_model_would_load_through_diffusers = lambda: True
w._warm_media_page()
for t in threading.enumerate():
    if t is not threading.current_thread() and t.name.startswith(("unsloth", "Thread")): t.join(30)
print("CHILD done", round(time.time() - t0, 2), p._started, flush=True)
'''
log = open(out, "w", encoding="utf-8", buffering=1); say = lambda *a: (print(*a, flush=True), print(*a, file=log))
try:
    exe = glob.glob(work + "/**/llama-server.exe", recursive=True)
    if not exe:
        rel = json.load(U.urlopen(U.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5", headers={"User-Agent": "ci"}), timeout=60))
        url = next(a["browser_download_url"] for x in rel for a in x["assets"] if a["name"].endswith("win-vulkan-x64.zip")); say("bin", url)
        zipfile.ZipFile(io.BytesIO(U.urlopen(url, timeout=300).read())).extractall(work); exe = glob.glob(work + "/**/llama-server.exe", recursive=True)
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"
    from huggingface_hub import hf_hub_download
    g = hf_hub_download("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf", local_dir=work)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    srv = sp.Popen([exe[0], "-m", g, "-ngl", "99", "-c", "8192", "--port", str(port)], stdout=open(work + "/srv.log", "w"), stderr=sp.STDOUT)
    for _ in range(240):
        try: U.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
        except Exception: time.sleep(.5)
    def answer(arm, i):
        T = []; ev = {}
        def child():
            time.sleep(6); home = tempfile.mkdtemp(dir=work); env = {**os.environ, "R24T_BE": be, "UNSLOTH_STUDIO_HOME": home, "PYTHONIOENCODING": "utf-8"}
            if arm == "main": env["R24T_AHEAD"] = "0"
            ev["t0"] = time.time(); r = sp.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=200); ev["t1"] = time.time(); ev["log"] = (r.stdout + r.stderr[-1500:])
        th = threading.Thread(target=child) if arm != "none" else None
        if th: th.start()
        req = U.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps({"prompt": "Write a very long story about a lighthouse.", "n_predict": 2400, "ignore_eos": True, "stream": True, "seed": 1, "cache_prompt": False}).encode(), headers={"Content-Type": "application/json"})
        for l in U.urlopen(req, timeout=300):
            if l.startswith(b"data:"): T.append(time.time())
        if th: th.join()
        t0, t1 = ev.get("t0", T[0] + 6), min(ev.get("t1", T[0] + 20), T[-1]); rate = lambda a, b: round(sum(a <= t < b for t in T) / max(b - a, .01), 1)
        gaps = [b - a for a, b in zip(T, T[1:]) if t0 <= a <= t1]
        say("CHAT " + json.dumps(dict(arm=arm, i=i, before=rate(T[0] + 1, t0), during=rate(t0, t1), seconds=round(ev.get("t1", t1) - t0, 1), after=rate(t1 + .5, T[-1]) if T[-1] - t1 > 2 else None, longest_gap_ms=round(max(gaps) * 1e3), total_s=round(T[-1] - T[0], 2), n=len(T))))
        if i == 0 and arm != "none": say(ev["log"][-3500:])
    answer("none", 9)
    for i, a in enumerate(("main", "on", "on", "main", "none")): answer(a, i // 2 if a != "none" else 0)
    srv.kill()
except Exception as e:
    import traceback; say("CHATPROBE FAILED", traceback.format_exc())
