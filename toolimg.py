"""NPU tool-result image check through Unsloth Studio. env: BASE, PW, OUT, TAG. argv: toolimg <model>

Writes one JSON line per measurement to $OUT/<TAG>.jsonl and a human log line per step.
kind: chat (default) or spec:<base model id fragment> to measure a draft-model pair against its base.
"""

import base64
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

BASE = os.environ["BASE"].rstrip("/")
OUT = Path(os.environ["OUT"])
OUT.mkdir(parents = True, exist_ok = True)
TAG = os.environ.get("TAG", "x")
TOKEN = None
JSONL = OUT / f"{TAG}.jsonl"


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{TAG}]", *a, flush = True)


def record(**row):
    row["t"] = time.strftime("%H:%M:%S")
    with open(JSONL, "a") as f:
        f.write(json.dumps(row) + "\n")


def call(method, path, body = None, timeout = 60, stream = False):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"}, method = method)
    if TOKEN:
        req.add_header("Authorization", "Bearer " + TOKEN)
    resp = urllib.request.urlopen(req, timeout = timeout)
    return resp if stream else json.load(resp)


def safe(method, path, body = None, timeout = 60):
    try:
        return {"ok": True, "body": call(method, path, body, timeout)}
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "body": e.read().decode("utf-8", "replace")[:1500]}
    except Exception as e:
        return {"ok": False, "error": repr(e)[:800]}


def relogin():
    global TOKEN
    TOKEN = None
    TOKEN = call("POST", "/api/auth/login", {"username": "unsloth", "password": os.environ["PW"]})["access_token"]


def models():
    relogin()
    return call("GET", "/api/npu/models")["models"]


def pick(ms, want):
    exact = [m for m in ms if m["id"].lower() == want.lower() + "-flm"]
    if exact:
        return exact[0]
    for m in ms:
        if want.lower() in m["id"].lower() and "hipep" not in m["id"].lower():
            return m
    return None


def png(rgb, w = 64, h = 64):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    body = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + body).decode()


RED, GREEN, BLUE, YELLOW = (220, 20, 20), (20, 200, 20), (20, 20, 220), (230, 220, 20)
LOG_LINE = "The lighthouse keeper logged the wind, the swell, the ships that passed and the lamp oil used each night."
SHORT = "Write a long, detailed story about a lighthouse keeper and a storm. Keep going for several paragraphs."
CODE = "Write a Python function that parses an ISO 8601 date string without any imports, with docstring and tests."
WEATHER = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
                                             "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                            "required": ["city"]}}}]
CAMERA = [{"type": "function", "function": {"name": "take_photo", "description": "Takes a photo with the camera.",
                                            "parameters": {"type": "object", "properties": {}}}}]


def long_prompt(words):
    n = max(1, words // 20)
    return " ".join([LOG_LINE] * n) + "\n\nSummarize this log in two sentences."


def chat(mid, messages, max_tokens, **extra):
    relogin()
    body = {"model": f"lemonade:{mid}", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": False}
    body.update(extra)
    t0 = time.time()
    r = safe("POST", "/v1/chat/completions", body, 1800)
    wall = time.time() - t0
    if not r["ok"]:
        return {"ok": False, "wall": wall, "err": r.get("status"), "body": (r.get("body") or r.get("error") or "")[:500]}
    b = r["body"]
    msg = (b.get("choices") or [{}])[0].get("message") or {}
    u = b.get("usage") or {}
    return {"ok": True, "wall": wall, "usage": u, "content": msg.get("content") or "",
            "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "tool_calls": msg.get("tool_calls") or [], "finish": (b.get("choices") or [{}])[0].get("finish_reason")}


def speed(mid, label, messages, max_tokens, reps, **extra):
    vals = []
    for i in range(reps):
        c = chat(mid, messages, max_tokens, **extra)
        if not c["ok"]:
            log("SPEED", label, "failed", c)
            record(model = mid, test = label, rep = i, ok = False, err = c)
            return None
        u = c["usage"]
        total = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
        row = dict(model = mid, test = label, rep = i, ok = True, prompt_tokens = u.get("prompt_tokens"),
                   completion_tokens = u.get("completion_tokens"), decode_tps = u.get("decoding_speed_tps"),
                   prefill_tps = u.get("prefill_speed_tps"), ttft_s = u.get("prefill_duration_ttft"),
                   wall_s = round(c["wall"], 3), total_tps = round(total / c["wall"], 2) if c["wall"] else None,
                   kv_capacity = u.get("max_kv_token_capacity"))
        record(**row)
        vals.append(row)
        log("SPEED", label, f"rep{i}", "prompt", row["prompt_tokens"], "out", row["completion_tokens"],
            "decode", round(row["decode_tps"] or 0, 2), "prefill", round(row["prefill_tps"] or 0, 1),
            "ttft", round(row["ttft_s"] or 0, 2), "total_tps", row["total_tps"])
    return vals


def feature(mid, name, ok, detail):
    record(model = mid, test = name, ok = bool(ok), detail = detail)
    log("FEATURE", name, "PASS" if ok else "FAIL", json.dumps(detail)[:400])


def load(m):
    relogin()
    t0 = time.time()
    r = safe("POST", "/api/inference/load", {"model_path": f"lemonade:{m['id']}", "max_seq_length": 0}, 3600)
    secs = time.time() - t0
    record(model = m["id"], test = "load_auto", ok = r["ok"], secs = round(secs, 1), detail = r if not r["ok"] else None)
    log("load", m["id"], "ok" if r["ok"] else json.dumps(r)[:600], f"{secs:.0f}s")
    return r["ok"]


def unload(m):
    relogin()
    safe("POST", "/api/inference/unload", {"model_path": f"lemonade:{m['id']}"}, 300)


def pull(m):
    if m.get("downloaded"):
        return True
    relogin()
    t0 = time.time()
    ok, err = False, None
    try:
        resp = call("POST", f"/api/npu/models/{m['id']}/download", None, timeout = 7200, stream = True)
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("data:"):
                ev = json.loads(line[5:])
                if ev.get("event") in ("complete", "error", "cancelled"):
                    ok, err = ev.get("event") == "complete", ev.get("error")
                    break
    except Exception as e:
        err = repr(e)[:400]
    secs = time.time() - t0
    record(model = m["id"], test = "pull", ok = ok, secs = round(secs, 1), size_gb = m.get("size_gb"), err = err)
    log("pull", m["id"], "ok" if ok else err, f"{secs:.0f}s")
    return ok


def run_toolimg(want):
    m = pick(models(), want)
    if m is None or not pull(m) or not load(m):
        return False
    mid = m["id"]
    call1 = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                                                 "function": {"name": "take_photo", "arguments": "{}"}}]}
    result = {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "photo taken"},
                                                                    {"type": "image_url", "image_url": {"url": png(GREEN)}}]}
    ask = {"role": "user", "content": "Take a photo with the camera tool and tell me what color it shows. One word."}
    ok = True
    try:
        chat(mid, [{"role": "user", "content": "Say hi."}], 16, enable_thinking = False)
        for rep in range(3):
            c = chat(mid, [{"role": "user", "content": [{"type": "text", "text": "What single color fills this image? One word."},
                                                        {"type": "image_url", "image_url": {"url": png(RED)}}]}],
                     256, enable_thinking = False)
            feature(mid, "image_input", c["ok"] and "red" in c["content"].lower(),
                    {"rep": rep, "content": c.get("content", "")[:200], "err": c.get("err"), "body": c.get("body")})
            c = chat(mid, [ask, call1, result], 256, tools = CAMERA, enable_thinking = False)
            feature(mid, "tool_result_image_last", c["ok"] and "green" in c["content"].lower(),
                    {"rep": rep, "content": c.get("content", "")[:200], "err": c.get("err"), "body": c.get("body")})
            c = chat(mid, [ask, call1, result, {"role": "user", "content": "What color was the photo? One word."}],
                     256, tools = CAMERA, enable_thinking = False)
            feature(mid, "tool_result_image_then_question", c["ok"] and "green" in c["content"].lower(),
                    {"rep": rep, "content": c.get("content", "")[:200], "err": c.get("err"), "body": c.get("body")})
    finally:
        unload(m)
    return ok


def status(label):
    relogin()
    st = call("GET", "/api/npu/status")
    log("status", label, json.dumps({k: st.get(k) for k in ("state", "versions", "loaded_model", "error")}))
    record(test = "status", label = label, versions = st.get("versions"), state = st.get("state"))


def enable():
    relogin()
    r = safe("POST", "/api/npu/enable", {}, 1800)
    log("enable", "ok" if r["ok"] else json.dumps(r)[:600])
    status("after-enable")
    return r["ok"]


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    fn = {"enable": enable, "toolimg": run_toolimg}[cmd]
    try:
        ok = fn(*args)
    except Exception as e:
        log("crashed", cmd, args, repr(e)[:600])
        ok = False
    with open(OUT / f"{TAG}-results.txt", "a") as f:
        f.write(f"{cmd} {' '.join(args)} -> {'OK' if ok else 'FAIL'}\n")
    sys.exit(0 if ok else 1)
