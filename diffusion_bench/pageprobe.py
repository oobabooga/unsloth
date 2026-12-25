"""pageprobe.py: what a user notices who opens the Images page and makes NO picture: how fast Studio answers other requests, and chat through Studio.
fetch() before the server starts (chat arm only), run(client, mode, out) on a new Studio home. Lines: PROBE {json}."""
import glob, io, json, os, subprocess as sp, sys, tempfile, threading, time, urllib.request as U, zipfile
from pathlib import Path
REPO, GGUF = "unsloth/Qwen3-1.7B-GGUF", "Qwen3-1.7B-Q4_K_M.gguf"
def work():
    d = os.path.join(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir(), "r24t_chat"); os.makedirs(d, exist_ok=True); return d
def fetch(say):
    """llama.cpp's own Windows build + a small chat model; every download has a time limit (job f hung 20 minutes in one)."""
    w = work(); t0 = time.time()
    if os.environ.get("R24T_SERVER"): return os.environ["R24T_SERVER"], os.environ["R24T_GGUF"]
    exe = glob.glob(w + "/**/llama-server.exe", recursive=True)
    if not exe:
        url = "https://github.com/ggml-org/llama.cpp/releases/download/b13710/llama-b13710-bin-win-vulkan-x64.zip"
        sp.run([sys.executable, "-c", "import sys,urllib.request as U,zipfile,io; zipfile.ZipFile(io.BytesIO(U.urlopen(sys.argv[1],timeout=60).read())).extractall(sys.argv[2])", url, w], timeout=240, check=True)
        exe = glob.glob(w + "/**/llama-server.exe", recursive=True); say("PROBE llama.cpp here after", round(time.time() - t0, 1), "s")
    g = os.path.join(w, GGUF)
    if not os.path.isfile(g):
        for end in dict.fromkeys([os.environ.get("HF_ENDPOINT") or "https://huggingface.co", "https://huggingface.co"]):
            try: sp.run([sys.executable, "-c", f"from huggingface_hub import hf_hub_download as h; h({REPO!r},{GGUF!r},local_dir={w!r},token=False)"], env={**os.environ, "HF_ENDPOINT": end}, timeout=300, check=True); break
            except Exception as e: say("PROBE model not from this address:", type(e).__name__)
        say("PROBE model here after", round(time.time() - t0, 1), "s")
    assert os.path.isfile(g), "no chat model"
    return exe[0], g
def gpu_mib():
    try:
        import common as C
        return (C.gpu_query() or {}).get("used_mib")
    except Exception as e: return type(e).__name__
def run(client, mode, out):
    log = open(Path(out) / "pageprobe.log", "a", encoding="utf-8", buffering=1); say = lambda *a: (print(*a, flush=True), print(*a, file=log))
    lat, stop = [], threading.Event(); paths = ("/api/health", "/api/inference/status")
    def pinger():
        i = 0
        while not stop.is_set():
            t = time.time(); p = paths[i % 2]; i += 1
            try: client.request("GET", p, timeout=60); lat.append((t, time.time() - t, p))
            except Exception as e: lat.append((t, 60.0, p)); say("PROBE ping failed", str(e)[:200])
            time.sleep(.05)
    def part(a, b):
        v = sorted(x[1] * 1e3 for x in lat if a <= x[0] < b); n = len(v)
        return dict(n=n, median_ms=round(v[n // 2]), p95_ms=round(v[int(n * .95)]), max_ms=round(v[-1]), over_300ms=sum(x > 300 for x in v), waited_s=round(sum(v) / 1e3, 2)) if n else None
    def answer(name, tokens):
        T = []; t0 = time.time()
        body = {"model": "default", "stream": True, "temperature": 0, "max_tokens": tokens, "messages": [{"role": "user", "content": "Write a very long story about a lighthouse keeper, at least 5000 words."}]}
        req = U.Request(client.base_url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "Authorization": f"Bearer {client.token}"})
        for l in U.urlopen(req, timeout=120):
            if l.startswith(b"data:") and (b'"content"' in l or b'"reasoning_content"' in l): T.append(time.time())
        T = T[1:]; first = T[0] - t0; dt = T[-1] - T[0]; gaps = [b - a for a, b in zip(T, T[1:])]
        cut = lambda a, b: round(sum(a <= t - t0 < b for t in T) / (b - a), 1)
        r = dict(mode=mode, answer=name, first_word_s=round(first, 2), rate=round(len(T) / dt, 1), n=len(T), total_s=round(T[-1] - t0, 2), longest_gap_ms=round(max(gaps) * 1e3), by_2s=[cut(k, k + 2) for k in range(0, int(T[-1] - t0) - 1, 2)])
        say("PROBE " + json.dumps(r)); return r
    try:
        if mode == "chat":
            client.request("POST", "/api/inference/load", {"model_path": fetch(say)[1], "max_seq_length": 8192}, timeout=300)
            for _ in range(240):
                st = client.request("GET", "/api/inference/status", timeout=60)
                if st.get("loaded") or st.get("active_model"): break
                time.sleep(.5)
            say("PROBE chat model", str(st)[:300]); answer("warm-up", 200); answer("before 1", 1500); answer("before 2", 1500)
        else:
            threading.Thread(target=pinger, daemon=True).start(); time.sleep(4)
        m0 = gpu_mib(); t0 = time.time(); client.images_gallery()
        if mode == "chat":
            time.sleep(max(0, 5.2 - (time.time() - t0))); answer("5 s after the page opened", 2500); time.sleep(max(0, 25 - (time.time() - t0))); answer("after", 1500)
        else:
            time.sleep(25); stop.set()
            for a, b in ((-4, 0), (0, 4), (4, 10), (10, 16), (16, 25)): say("PROBE " + json.dumps(dict(mode=mode, from_s=a, to_s=b, **(part(t0 + a, t0 + b) or {}))))
            slow = sorted(((round(x[1], 2), round(x[0] - t0, 1), x[2]) for x in lat), reverse=True)[:6]; say("PROBE slowest", slow)
        say("PROBE", json.dumps(dict(mode=mode, gpu_mib_before=m0, gpu_mib_after=gpu_mib())))
    except Exception:
        import traceback; say("PROBE FAILED", traceback.format_exc())
