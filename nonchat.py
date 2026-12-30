"""FastFlowLM 1.0.17 models Unsloth Studio hides (reranker, embeddings, speech, next-edit, decision) plus --kv-spill-dir,
run straight on `flm serve`. env: FLM (path to the flm wrapper), FLM_MODEL_PATH, OUT, WAV. argv: none."""

import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

FLM = os.environ["FLM"]
OUT = Path(os.environ["OUT"])
OUT.mkdir(parents = True, exist_ok = True)
JSONL = OUT / "nonchat.jsonl"
PORT = 18950


def log(*a):
    print(time.strftime("%H:%M:%S"), "[nonchat]", *a, flush = True)


def record(**row):
    with open(JSONL, "a") as f:
        f.write(json.dumps(row) + "\n")


def http(method, path, body = None, timeout = 600, raw = None, ctype = "application/json"):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data, {"Content-Type": ctype}, method = method)
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(req, timeout = timeout)
        text = resp.read().decode("utf-8", "replace")
        return {"ok": True, "status": resp.status, "secs": time.time() - t0, "text": text}
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "secs": time.time() - t0, "text": e.read().decode("utf-8", "replace")[:1500]}
    except Exception as e:
        return {"ok": False, "status": None, "secs": time.time() - t0, "text": repr(e)[:800]}


def flm(*args, timeout = 3600):
    env = dict(os.environ, FLM_DISABLE_UPDATE_CHECK = "1")
    p = subprocess.run([FLM, *args], capture_output = True, text = True, timeout = timeout, env = env)
    return p.returncode, (p.stdout + p.stderr)[-1500:]


def pull(tag):
    t0 = time.time()
    code, out = flm("pull", tag)
    log("pull", tag, "ok" if code == 0 else out[-400:], f"{time.time() - t0:.0f}s")
    record(test = "pull", model = tag, ok = code == 0, secs = round(time.time() - t0, 1), out = None if code == 0 else out[-400:])
    return code == 0


class Serve:
    def __init__(self, *args):
        self.args = args

    def __enter__(self):
        env = dict(os.environ, FLM_DISABLE_UPDATE_CHECK = "1")
        self.log = open(OUT / f"serve-{uuid.uuid4().hex[:6]}.log", "w")
        self.p = subprocess.Popen([FLM, "serve", *self.args, "--port", str(PORT), "--host", "127.0.0.1"],
                                  stdout = self.log, stderr = subprocess.STDOUT, env = env)
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.p.poll() is not None:
                break
            if http("GET", "/v1/models", timeout = 5)["ok"]:
                log("serve up", self.args, f"{time.time() - t0:.0f}s")
                record(test = "serve_up", args = self.args, secs = round(time.time() - t0, 1))
                return self
            time.sleep(2)
        log("serve did not come up", self.args, "exit", self.p.poll())
        record(test = "serve_up", args = self.args, ok = False, exit = self.p.poll())
        return self

    def __exit__(self, *exc):
        self.p.terminate()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()
        time.sleep(3)


def check(name, model, r, ok, detail = None):
    record(test = name, model = model, ok = bool(ok), status = r.get("status"), secs = round(r.get("secs") or 0, 3),
           detail = detail if detail is not None else r.get("text", "")[:600])
    log("FEATURE", name, model, "PASS" if ok else "FAIL", r.get("status"), f"{r.get('secs', 0):.2f}s",
        (json.dumps(detail) if detail is not None else r.get("text", ""))[:300])


def j(r):
    try:
        return json.loads(r["text"])
    except Exception:
        return {}


def rerank():
    tag = "qwen3-reranker:8b"
    if not pull(tag):
        return
    docs = ["The Eiffel Tower is in Paris and was finished in 1889.", "Bananas are rich in potassium.",
            "Paris is the capital of France.", "The Great Wall is in China."]
    with Serve(tag):
        for i in range(3):
            r = http("POST", "/v1/rerank", {"model": tag, "query": "What is the capital of France?", "documents": docs,
                                            "top_n": 4, "return_documents": True})
            res = j(r).get("results") or []
            top = res[0].get("index") if res else None
            check("rerank", tag, r, r["ok"] and top == 2, {"order": [x.get("index") for x in res],
                                                          "scores": [round(x.get("relevance_score", 0), 3) for x in res]})
        long_doc = " ".join(["Paris is the capital of France and its largest city."] * 150)
        r = http("POST", "/v1/rerank", {"model": tag, "query": "capital of France", "documents": [long_doc] * 4})
        check("rerank_4x2k_docs", tag, r, r["ok"], {"secs": round(r["secs"], 2)})


def embeddings():
    tag = "embed-gemma2:740m"
    if not (pull(tag) and pull("qwen3:0.6b")):
        return
    with Serve("qwen3:0.6b", "--embed", tag):
        vecs = {}
        for text in ("A cat sits on the mat.", "A kitten is resting on a rug.", "Stock prices fell sharply today."):
            r = http("POST", "/v1/embeddings", {"model": tag, "input": text})
            vecs[text] = ((j(r).get("data") or [{}])[0]).get("embedding")
            check("embed_text", tag, r, r["ok"] and vecs[text], {"dims": len(vecs[text] or [])})

        def cos(a, b):
            if not a or not b:
                return None
            dot = sum(x * y for x, y in zip(a, b))
            na = sum(x * x for x in a) ** 0.5
            nb = sum(x * x for x in b) ** 0.5
            return dot / (na * nb)

        a, b, c = vecs.values()
        near, far = cos(a, b), cos(a, c)
        record(test = "embed_similarity", model = tag, ok = bool(near and far and near > far), near = near, far = far)
        log("FEATURE embed_similarity", "near", near, "far", far)
        r = http("POST", "/v1/embeddings", {"model": tag, "input": "A cat.", "dimensions": 256})
        dims = len(((j(r).get("data") or [{}])[0]).get("embedding") or [])
        check("embed_dimensions_256", tag, r, r["ok"] and dims == 256, {"dims": dims})
        long_text = " ".join(["The lighthouse keeper logged the weather every night."] * 180)
        r = http("POST", "/v1/embeddings", {"model": tag, "input": long_text})
        check("embed_2k_tokens", tag, r, r["ok"], {"secs": round(r["secs"], 3)})
        r = http("POST", "/v1/chat/completions", {"model": "qwen3:0.6b", "messages": [{"role": "user", "content": "Say hi."}],
                                                  "max_tokens": 16})
        check("chat_next_to_embed", "qwen3:0.6b", r, r["ok"])


def asr():
    wav = Path(os.environ["WAV"])
    for tag in ("parakeet-tdt-v2:0.6b", "parakeet-tdt-v3:0.6b"):
        if not pull(tag):
            continue
        with Serve("-a", tag):
            boundary = uuid.uuid4().hex
            parts = [f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{tag}\r\n".encode(),
                     f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"jfk.wav\"\r\n"
                     f"Content-Type: audio/wav\r\n\r\n".encode() + wav.read_bytes() + b"\r\n",
                     f"--{boundary}--\r\n".encode()]
            for i in range(3):
                r = http("POST", "/v1/audio/transcriptions", raw = b"".join(parts),
                         ctype = f"multipart/form-data; boundary={boundary}")
                text = (j(r).get("text") or r["text"]).lower()
                check("transcribe_jfk_11s", tag, r, r["ok"] and "ask not what your country" in text,
                      {"text": text[:200], "secs": round(r["secs"], 3)})


def next_edit():
    prompt = ("<|file_sep|>utils.py\ndef get_time_of_day():\n    from datetime import datetime\n    hour = datetime.now().hour\n"
              "    if hour < 12:\n        return \"morning\"\n    elif hour < 18:\n        return \"afternoon\"\n    else:\n"
              "        return \"evening\"\n\n<|file_sep|>greet.py.diff\noriginal:\ndef greet():\n    print(\"Hello!\")\nupdated:\n"
              "def greet(name):\n    print(f\"Hello, {name}!\")\n<|file_sep|>original/greet.py\ndef greet(name):\n"
              "    print(f\"Hello, {name}!\")\n\ngreet(\"Alice\")\n<|file_sep|>current/greet.py\nfrom utils import get_time_of_day\n\n"
              "def greet(name):\n    print(f\"Hello, {name}!\")\n\ngreet(\"Alice\")\n<|file_sep|>updated/greet.py")
    for tag in ("sweep-next-edit:0.5b", "sweep-next-edit:1.5b"):
        if not pull(tag):
            continue
        with Serve(tag):
            for i in range(3):
                r = http("POST", "/v1/completions", {"model": tag, "prompt": prompt, "max_tokens": 256, "temperature": 0})
                body = j(r)
                text = ((body.get("choices") or [{}])[0]).get("text") or ""
                check("next_edit", tag, r, r["ok"] and "get_time_of_day()" in text,
                      {"text": text[:300], "usage": body.get("usage"), "secs": round(r["secs"], 3)})
            r = http("POST", "/v1/chat/completions", {"model": tag, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
            check("next_edit_chat_endpoint", tag, r, True, {"status": r["status"], "text": r["text"][:200]})


def decision():
    q = {"state": "I was charged twice and my parcel never arrived. Please refund one charge.",
         "questions": {"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
                       "team": {"type": "choice", "instructions": "Which team should handle this?",
                                "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels",
                                             "technical": "App or site faults"}},
                       "anger": {"type": "score", "instructions": "How upset is the customer?",
                                 "criteria": ["calm", "annoyed", "angry"]}}}
    for tag in ("d1-omni:600m", "d1:2b", "d1:3b"):
        if not pull(tag):
            continue
        with Serve("--decision", tag):
            r = http("GET", "/v1/systemone/models")
            check("decision_models", tag, r, r["ok"], j(r))
            for i in range(3):
                r = http("POST", "/v1/systemone", {"model": tag, **q})
                ans = j(r).get("answers") or {}
                ok = r["ok"] and (ans.get("refund") or {}).get("noul", 0) > 0.5 and (ans.get("team") or {}).get("choice") == "billing"
                check("decision", tag, r, ok, {"answers": ans, "secs": round(r["secs"], 3)})


def kv_spill():
    if not (pull("qwen3:0.6b") and pull("qwen3.5:0.8b")):
        return
    system = " ".join(["You are a careful assistant for a lighthouse logbook. Follow the log format exactly."] * 150)
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": "Say hi."}]
    for label, extra in (("no_spill", ()), ("spill", ("--kv-spill-dir", str(OUT.parent / "kvspill"), "--kv-spill-max-gb", "8"))):
        with Serve("qwen3:0.6b", *extra):
            first = http("POST", "/v1/chat/completions", {"model": "qwen3:0.6b", "messages": msgs, "max_tokens": 8})
            other = http("POST", "/v1/chat/completions", {"model": "qwen3.5:0.8b",
                                                          "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8})
            back = http("POST", "/v1/chat/completions", {"model": "qwen3:0.6b", "messages": msgs, "max_tokens": 8})
            ttft = lambda r: ((j(r).get("usage") or {}).get("prefill_duration_ttft"))
            cache = lambda r: ((j(r).get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            detail = {"first_ttft": ttft(first), "switch_ok": other["ok"], "back_ttft": ttft(back), "back_cached": cache(back),
                      "back_secs": round(back["secs"], 3)}
            check(f"kv_spill_{label}", "qwen3:0.6b", back, first["ok"] and back["ok"], detail)


if __name__ == "__main__":
    code, out = flm("version", "--json", timeout = 60)
    log("flm version", out.strip()[-200:])
    for step in (rerank, embeddings, asr, next_edit, decision, kv_spill):
        try:
            step()
        except Exception as e:
            log("step crashed", step.__name__, repr(e)[:400])
            record(test = step.__name__, ok = False, crashed = repr(e)[:400])
    sys.exit(0)
