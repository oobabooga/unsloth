"""Documents read by an NPU vision model, through Unsloth Studio's own API. Needs pillow.
env: BASE, PW, OUT, TAG, MODEL (default qwen3.5-2b-FLM), KEEP=1 keeps the knowledge base.
Run it on the PR and on main: on main the scan and the picture must fail. Exit code = number of failed checks."""

import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BASE = os.environ["BASE"].rstrip("/")
OUT = Path(os.environ["OUT"])
OUT.mkdir(parents = True, exist_ok = True)
TAG = os.environ.get("TAG", "x")
MODEL = os.environ.get("MODEL", "qwen3.5-2b-FLM")
TOKEN = ""
fails = []

# Letter page at 150 DPI, the size Unsloth Studio renders a scan at. (point size, line)
PAGE = [
    (28, "HARBOR LEDGER 1947"),
    (16, "Captain Whitcombe signed the manifest on Tuesday."),
    (12, "The schooner carried 312 crates of lanterns and copper wire."),
    (12, "Payment was due in Rotterdam before the November storms."),
    (9, "Inspector Okafor weighed every barrel twice near the granary."),
]


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{TAG}]", *a, flush = True)


def record(test, ok = True, **row):
    if not ok:
        fails.append(test)
    with open(OUT / f"{TAG}.jsonl", "a", encoding = "utf-8") as f:
        f.write(json.dumps(dict(test = test, ok = bool(ok), model = MODEL, **row)) + "\n")
    log("ok  " if ok else "FAIL", test, json.dumps(row)[:600])


def request(method, path, data = None, ctype = "application/json"):
    return urllib.request.Request(BASE + path, data, {"Content-Type": ctype, "Authorization": f"Bearer {TOKEN}"}, method = method)


def http(method, path, body = None, timeout = 900, raw = None, ctype = "application/json"):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    t0 = time.time()
    try:
        with urllib.request.urlopen(request(method, path, data, ctype), timeout = timeout) as r:
            got, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        got, status = e.read(), e.code
    except Exception as e:  # noqa: BLE001
        got, status = json.dumps({"error": repr(e)[:500]}).encode(), None
    try:
        js = json.loads(got)
    except ValueError:
        js = None
    return {"ok": status is not None and status < 300, "secs": round(time.time() - t0, 2), "json": js,
            "error": None if status is not None and status < 300 else f"{status} {got[:400].decode('utf-8', 'replace')}"}


def login():
    global TOKEN
    r = http("POST", "/api/auth/login", {"username": "unsloth", "password": os.environ["PW"]})
    if not r["ok"]:
        sys.exit(f"login failed: {r['error']}")
    TOKEN = r["json"]["access_token"]


def pull():
    t0, last = time.time(), {}
    try:
        with urllib.request.urlopen(request("POST", f"/api/npu/models/{urllib.parse.quote(MODEL)}/download"), timeout = 7200) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:"):
                    last = json.loads(line[5:])
                    if last.get("event") in ("complete", "error", "cancelled"):
                        break
    except urllib.error.HTTPError as e:
        last = {"event": "http", "error": f"{e.code} {e.read()[:300]}"}
    record("download", last.get("event") == "complete", secs = round(time.time() - t0), end = last)


def load(**extra):
    r = http("POST", "/api/inference/load", {"model_path": f"lemonade:{MODEL}", "max_seq_length": 8192, **extra})
    st = http("GET", "/api/inference/status")["json"] or {}
    record("load", r["ok"] and bool(st.get("is_vision")), secs = r["secs"], asked = extra, is_vision = st.get("is_vision"),
           ctx = st.get("context_length"), pre_resize = st.get("npu_img_pre_resize"), error = r["error"])
    return r["ok"]


def chat(prompt, max_tokens = 60):
    body = {"model": f"lemonade:{MODEL}", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "enable_thinking": False}
    t0, first, text, error = time.time(), None, "", None
    try:
        with urllib.request.urlopen(request("POST", "/v1/chat/completions", json.dumps(body).encode()), timeout = 700) as r:
            for line in r:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                event = json.loads(line[5:])
                error = error or event.get("error")
                delta = ((event.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if delta:
                    first = first or time.time() - t0
                    text += delta
    except urllib.error.HTTPError as e:
        error = f"{e.code} {e.read()[:300]}"
    except Exception as e:  # noqa: BLE001
        error = repr(e)[:300]
    return {"first_token_s": first and round(first, 2), "total_s": round(time.time() - t0, 2), "text": text[:300], "error": error}


def font(px):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf",
                 "arial.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default(px)


def scan_pdf(pages, mark):
    """Image-only pages: no text layer, so only OCR can read them. The mark keeps two scans from being deduplicated."""
    images = []
    for number in range(1, pages + 1):
        page, y = Image.new("RGB", (1275, 1650), "white"), 150
        draw = ImageDraw.Draw(page)
        for size, line in PAGE:
            draw.text((110, y), line, "black", font(round(size * 150 / 72)))
            y += round(size * 150 / 72 * 2.4)
        draw.text((110, 1500), f"{mark} {number}", "black", font(25))
        images.append(page)
    out = io.BytesIO()
    images[0].save(out, "PDF", resolution = 150, save_all = True, append_images = images[1:])
    return out.getvalue()


def picture():
    image = Image.new("RGB", (900, 600), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((80, 180, 380, 480), "red")
    draw.text((430, 260), "PELICAN 88", "black", font(72))
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def words(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def ingest(kb, name, data, ctype, **fields):
    b = uuid.uuid4().hex
    raw = b"".join(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode() for k, v in fields.items())
    raw += f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name}\"\r\nContent-Type: {ctype}\r\n\r\n".encode() + data
    raw += f"\r\n--{b}--\r\n".encode()
    t0 = time.time()
    up = http("POST", f"/api/rag/knowledge-bases/{kb}/documents", raw = raw, ctype = f"multipart/form-data; boundary={b}")
    if not up["ok"]:
        return {"status": "upload_failed", "error": up["error"], "secs": up["secs"], "text": ""}
    job = {}
    while time.time() - t0 < 900:
        job = http("GET", f"/api/rag/jobs/{up['json']['jobId']}")["json"] or {}
        if job.get("status") in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.5)
    found = http("POST", "/api/rag/search", {"query": "harbor captain schooner pelican", "kb_id": kb, "top_k": 50})
    text = "\n".join(h["text"] for h in (found["json"] or {}).get("results", []) if h["documentId"] == up["json"]["documentId"])
    return {"status": job.get("status"), "error": job.get("error"), "unread": job.get("unreadPages"), "secs": round(time.time() - t0, 1), "text": text}


def read_scan(kb, name, mark):
    got = ingest(kb, name, scan_pdf(1, mark), "application/pdf", ocr = "true", caption = "false")
    heard = set(words(got["text"]))
    recall = [{"pt": size, "found": round(sum(w in heard for w in words(line)) / len(words(line)), 2)} for size, line in PAGE]
    # 9 pt is reported, not required: FastFlowLM shrinks a page to 720 px high unless told otherwise.
    record("scanned_pdf", got["status"] == "completed" and all(r["found"] >= 0.8 for r in recall if r["pt"] >= 12), name = name, recall = recall, **got)


def main():
    login()
    st = http("GET", "/api/npu/status")["json"] or {}
    log("npu", {k: st.get(k) for k in ("state", "versions", "error")})
    pull()
    if not load():
        sys.exit("the model did not load")
    made = http("POST", "/api/rag/knowledge-bases", {"name": f"npu-probe-{TAG}-{uuid.uuid4().hex[:6]}"})
    if not made["ok"]:
        sys.exit(f"no knowledge base: {made['error']}")
    kb = made["json"]["id"]
    try:
        alone = chat("Name three primary colors. One line.")
        record("chat_before", bool(alone["text"]), chat = alone)

        got = ingest(kb, "sign.png", picture(), "image/png")
        record("picture", got["status"] == "completed" and "pelican" in got["text"].lower(), **got)
        read_scan(kb, "scan-default.pdf", "Folio A")

        # A chat sent while a document is read waits for the page in progress, not for the document.
        pages = {}
        t = threading.Thread(target = lambda: pages.update(ingest(kb, "scan-3.pdf", scan_pdf(3, "Folio B"), "application/pdf", ocr = "true", caption = "false")))
        t0 = time.time()
        t.start()
        time.sleep(3)
        during = chat("Name three primary colors. One line.")
        chat_done = round(time.time() - t0, 1)
        t.join()
        record("chat_during_scan", bool(during["text"]) and pages.get("status") == "completed", alone = alone["first_token_s"],
               waited = during["first_token_s"], chat_done_s = chat_done, document_done_s = pages.get("secs"), document = pages.get("status"),
               error = during["error"] or pages.get("error"))

        # Same page at full size: how much of the small print the default 720 px costs.
        if load(npu_img_pre_resize = 0):
            read_scan(kb, "scan-full-size.pdf", "Folio C")
        after = chat("Name three primary colors. One line.")
        record("chat_after", bool(after["text"]), chat = after)
    finally:
        if os.environ.get("KEEP") != "1":
            http("DELETE", f"/api/rag/knowledge-bases/{kb}")
    log("failed:", fails or "nothing")
    return len(fails)


if __name__ == "__main__":
    sys.exit(main())
