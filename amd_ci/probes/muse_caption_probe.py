#!/usr/bin/env python3
"""Probe: what Muse Glimmer answers to the captioner requests of this checkout (unslothai/unsloth#24884). Stdlib only."""
import argparse, base64, json, os, re, shutil, socket, subprocess, sys, tarfile, time, urllib.error, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = {'_CAPTION_PROMPT': "Read this figure or image from a document for search indexing.\nFirst, on a line 'TEXT:', transcribe every piece of visible text exactly as written, in reading order: the title, axis labels and units, legend and series names, EVERY box / node / arrow label, table headers and cells, equations, and footnotes. List each distinct label even if it is small.\nThen, on a line 'SUMMARY:', add one or two sentences on what it shows (chart type and trend, diagram subject, table topic, or photo content).\nReport only what is visible. Transcribe exactly; do not invent or guess any text, label, or number.", '_OCR_PROMPT': 'Transcribe all text on this document page exactly as it appears, in reading order, including any text inside figures, diagrams, charts, and tables (keep table rows readable). Output only the transcribed text, with no commentary or code fences. Preserve headings, lists, and line breaks. If the page has no readable text, output nothing.', '_DESCRIBE_PROMPT': 'Describe this image in one sentence for search: the main subjects, the setting, and any clearly visible text. Output only the sentence.'}
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/app-b13171-mix-036ab38-linux-x64-"
HF = "https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/"


def fetch(url, dest):
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        for i in range(5):
            try:
                with urllib.request.urlopen(url, timeout = 600) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                break
            except OSError:
                if i == 4:
                    raise
                time.sleep(10)
        tmp.replace(dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    cache = Path(os.environ.get("AMD_CI_WORK") or a.out.parent.parent) / "muse_cache"
    cache.mkdir(parents = True, exist_ok = True)
    src = (a.checkout / "studio/backend/core/rag/captioner.py").read_text(encoding = "utf-8")
    low = "_request_reasoning_kwargs(False)" in src
    describe = 96 if re.search(r"max_tokens = 96,", src) else 768
    kw = {"enable_thinking": False, **({"reasoning_effort": "low"} if low else {})}
    obs = {"state": a.state, "kwargs": kw, "describe_max_tokens": describe, "rows": []}
    model = fetch(HF + "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf", cache / "m.gguf")
    mm = fetch(HF + "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", cache / "mm.gguf")
    cats = fetch("http://images.cocodataset.org/val2017/000000039769.jpg", cache / "cats.jpg")
    images = {"photo": ("jpeg", cats), "chart": ("png", HERE / "muse_chart.png"), "page": ("png", HERE / "muse_page.png")}
    for flavor in ("rocm-gfx1151", "vulkan"):
        d = cache / flavor
        if not d.exists():
            with tarfile.open(fetch(REL + flavor + ".tar.gz", cache / (flavor + ".tgz"))) as t:
                t.extractall(d)
        exe = next(d.rglob("llama-server"))
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        log = a.out.parent / f"{a.state}_{flavor}.log"
        env = dict(os.environ, LD_LIBRARY_PATH = f"{exe.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}")
        base = f"http://127.0.0.1:{port}"
        with open(log, "w", encoding = "utf-8") as lf:
            p = subprocess.Popen([str(exe), "-m", str(model), "--mmproj", str(mm), "--host", "127.0.0.1", "--port", str(port), "-ngl", "99", "-c", "8192", "-ub", "2048", "-b", "2048", "-np", "1", "--jinja", "--no-warmup", "-lv", "4"], stdout = lf, stderr = subprocess.STDOUT, env = env)
        try:
            ready = False
            for _ in range(600):
                if p.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(base + "/health", timeout = 2) as r:
                        ready = r.status == 200
                except OSError:
                    pass
                if ready:
                    break
                time.sleep(1)
            text = log.read_text(encoding = "utf-8", errors = "replace")
            on_gpu = bool(re.search(r"(ROCm|Vulkan|HIP)\d* model buffer size", text))
            obs["server"] = {"flavor": flavor, "ready": ready, "on_gpu": on_gpu}
            if not (ready and on_gpu):
                continue
            for kind, img, mt in [("_DESCRIBE_PROMPT", i, describe) for i in images] + [("_CAPTION_PROMPT", "chart", 768), ("_OCR_PROMPT", "page", 2048)]:
                ext, path = images[img]
                url = f"data:image/{ext};base64," + base64.b64encode(path.read_bytes()).decode()
                body = {"model": "local", "messages": [{"role": "user", "content": [{"type": "text", "text": P[kind]}, {"type": "image_url", "image_url": {"url": url}}]}], "max_tokens": mt, "temperature": 0.0, "stream": False, "chat_template_kwargs": kw}
                row = {"kind": kind, "image": img, "max_tokens": mt}
                try:
                    req = urllib.request.Request(base + "/v1/chat/completions", data = json.dumps(body).encode(), headers = {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout = 1200) as r:
                        j = json.loads(r.read().decode())
                    c = j["choices"][0]
                    row.update(tokens = j["usage"]["completion_tokens"], finish = c["finish_reason"], content = (c["message"].get("content") or "").strip(), reasoning_chars = len(c["message"].get("reasoning_content") or ""))
                except Exception as e:
                    row["error"] = repr(e)[:300]
                obs["rows"].append(row)
                print(a.state, json.dumps(row)[:600], file = sys.stderr, flush = True)
            break
        finally:
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
