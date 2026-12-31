"""FastFlowLM 1.0.18 new-model sweep through Unsloth Studio's NPU path. env: BASE, PW, OUT, TAG. argv: model [kind]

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


def features(m):
    mid, vision, tools, reasoning = m["id"], m.get("supports_vision"), m.get("supports_tools"), m.get("supports_reasoning")
    c = chat(mid, [{"role": "user", "content": "Name three primary colors. One line."}], 1024, enable_thinking = False)
    feature(mid, "chat_thinking_off", c["ok"] and c["content"].strip(),
            {k: c.get(k) for k in ("content", "finish", "err", "body")} | {"reasoning_chars": len(c.get("reasoning") or "")})
    if reasoning:
        c = chat(mid, [{"role": "user", "content": "Is 391 prime? Answer yes or no with one line of why."}], 2048, enable_thinking = True)
        feature(mid, "chat_thinking_on", c["ok"] and c["content"].strip() and c.get("reasoning"),
                {"content": c.get("content", "")[:200], "reasoning_chars": len(c.get("reasoning") or ""),
                 "finish": c.get("finish"), "err": c.get("err"), "body": c.get("body")})
    if tools:
        c = chat(mid, [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}], 1024,
                 tools = WEATHER, tool_choice = "auto", enable_thinking = False)
        calls = c.get("tool_calls") or []
        args = calls[0]["function"].get("arguments") if calls else None
        feature(mid, "tool_call", c["ok"] and calls and "paris" in str(args).lower(),
                {"calls": calls[:2], "content": c.get("content", "")[:200], "err": c.get("err"), "body": c.get("body")})
    if vision:
        c = chat(mid, [{"role": "user", "content": [{"type": "text", "text": "What single color fills this image? One word."},
                                                     {"type": "image_url", "image_url": {"url": png(RED)}}]}],
                 1024, enable_thinking = False)
        feature(mid, "image_input", c["ok"] and "red" in c["content"].lower(),
                {"content": c.get("content", "")[:200], "err": c.get("err"), "body": c.get("body")})
    if vision and tools:
        msgs = [{"role": "user", "content": "Take a photo with the camera tool and tell me what color it shows. One word."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                                                     "function": {"name": "take_photo", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": [{"type": "text", "text": "photo taken"},
                                                                       {"type": "image_url", "image_url": {"url": png(GREEN)}}]}]
        c = chat(mid, msgs, 1024, tools = CAMERA, enable_thinking = False)
        feature(mid, "tool_result_image", c["ok"] and "green" in c["content"].lower(),
                {"content": c.get("content", "")[:200], "err": c.get("err"), "body": c.get("body")})
    frames = [png(x) for x in (RED, RED, GREEN, GREEN, BLUE, BLUE, YELLOW, YELLOW)]
    c = chat(mid, [{"role": "user", "content": [
        {"type": "text", "text": "This video shows solid colors one after another. List the colors in order."},
        {"type": "video_url", "video_url": {"frames": frames}}]}], 1024, enable_thinking = False)
    wants_video = "muse" in mid.lower()
    text = c.get("content", "").lower()
    in_order = all(text.find(a) < text.find(b) for a, b in (("red", "green"), ("green", "blue"), ("blue", "yellow"))) and "red" in text
    feature(mid, "video_frames" if wants_video else "video_refused_cleanly",
            (c["ok"] and in_order) if wants_video else (not c["ok"] and c.get("err") in (400, 422)),
            {"content": c.get("content", "")[:200], "err": c.get("err"), "body": c.get("body")})


def run_chat(want):
    ms = models()
    m = pick(ms, want)
    if m is None:
        log("not in catalog", want)
        record(model = want, test = "catalog", ok = False)
        return False
    record(model = m["id"], test = "catalog", ok = True,
           row = {k: m.get(k) for k in ("supports_reasoning", "supports_tools", "supports_vision", "max_context_length",
                                        "memory_needed_gb", "fits_memory", "size_gb", "labels")})
    log("catalog", m["id"], {k: m.get(k) for k in ("supports_reasoning", "supports_tools", "supports_vision",
                                                    "max_context_length", "memory_needed_gb", "fits_memory", "size_gb")})
    if not pull(m) or not load(m):
        return False
    ok = True
    try:
        chat(m["id"], [{"role": "user", "content": "Say hi."}], 16, enable_thinking = False)
        ok &= speed(m["id"], "decode_256", [{"role": "user", "content": SHORT}], 256, 3, enable_thinking = False) is not None
        ok &= speed(m["id"], "prefill_2k", [{"role": "user", "content": long_prompt(1600)}], 64, 3, enable_thinking = False) is not None
        ok &= speed(m["id"], "prefill_8k", [{"role": "user", "content": long_prompt(6400)}], 64, 3, enable_thinking = False) is not None
        features(m)
    finally:
        unload(m)
    return ok


def run_spec(want):
    """Greedy decode on chat and code prompts: the draft pair's own numbers; the base model ran the same prompts."""
    m = pick(models(), want)
    if m is None or not pull(m) or not load(m):
        return False
    try:
        chat(m["id"], [{"role": "user", "content": "Say hi."}], 16, enable_thinking = False)
        a = speed(m["id"], "spec_chat_256", [{"role": "user", "content": SHORT}], 256, 3, enable_thinking = False)
        b = speed(m["id"], "spec_code_256", [{"role": "user", "content": CODE}], 256, 3, enable_thinking = False)
        features(m)
    finally:
        unload(m)
    return a is not None and b is not None


def run_spec_base(want):
    m = pick(models(), want)
    if m is None or not m.get("downloaded") or not load(m):
        return False
    try:
        chat(m["id"], [{"role": "user", "content": "Say hi."}], 16, enable_thinking = False)
        a = speed(m["id"], "spec_chat_256", [{"role": "user", "content": SHORT}], 256, 3, enable_thinking = False)
        b = speed(m["id"], "spec_code_256", [{"role": "user", "content": CODE}], 256, 3, enable_thinking = False)
    finally:
        unload(m)
    return a is not None and b is not None


def run_prefill_only(want):
    """For the 1.0.16 vs 1.0.18 prefill claims: same prompts on whichever FastFlowLM this Studio runs."""
    m = pick(models(), want)
    if m is None or not pull(m) or not load(m):
        return False
    try:
        chat(m["id"], [{"role": "user", "content": "Say hi."}], 16, enable_thinking = False)
        a = speed(m["id"], "decode_256", [{"role": "user", "content": SHORT}], 256, 3, enable_thinking = False)
        b = speed(m["id"], "prefill_2k", [{"role": "user", "content": long_prompt(1600)}], 64, 3, enable_thinking = False)
        c = speed(m["id"], "prefill_8k", [{"role": "user", "content": long_prompt(6400)}], 64, 3, enable_thinking = False)
    finally:
        unload(m)
    return None not in (a, b, c)


def flm_memory():
    """Summed /proc status of every flm process, in MiB, plus what the machine has left."""
    out = {"RssAnon": 0, "RssFile": 0, "RssShmem": 0, "VmRSS": 0, "pids": 0}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if "flm" not in (d / "comm").read_text():
                continue
            st = dict(l.split(":", 1) for l in (d / "status").read_text().splitlines() if ":" in l)
        except OSError:
            continue
        out["pids"] += 1
        for k in ("RssAnon", "RssFile", "RssShmem", "VmRSS"):
            out[k] += int(st.get(k, "0 kB").split()[0]) // 1024
    mi = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines())
    for k in ("MemAvailable", "MemFree", "Cached"):
        out[k] = int(mi[k].split()[0]) // 1024
    return out


def load_ctx(m, ctx):
    relogin()
    r = safe("POST", "/api/inference/load", {"model_path": f"lemonade:{m['id']}", "max_seq_length": int(ctx)}, 3600)
    if not r["ok"]:
        log("load", m["id"], ctx, json.dumps(r)[:600])
    return r


def run_mem(want):
    """RAM besides the weights at three contexts: after load, then after four unrelated long prompts."""
    m = pick(models(), want)
    if m is None or not pull(m):
        return False
    ok = True
    for ctx in (8192, 16384, 32768):
        unload(m)
        time.sleep(8)
        before = flm_memory()
        r = load_ctx(m, ctx)
        if not r["ok"]:
            record(model = m["id"], test = "mem", ctx = ctx, ok = False, detail = r)
            ok = False
            continue
        chat(m["id"], [{"role": "user", "content": "Say hi."}], 16, enable_thinking = False)
        loaded = flm_memory()
        for i in range(4):
            words = int(ctx * 0.55)
            text = " ".join([f"Entry {i}-{n}: {LOG_LINE}" for n in range(max(1, words // 24))])
            c = chat(m["id"], [{"role": "user", "content": text + " Summarize this log in two sentences."}], 64, enable_thinking = False)
            log("MEM prompt", ctx, i, (c.get("usage") or {}).get("prompt_tokens"), c.get("err"), str(c.get("body"))[:200])
        used = flm_memory()
        row = dict(model = m["id"], test = "mem", ctx = ctx, ok = True, before = before, loaded = loaded, used = used,
                   size_gb = m.get("size_gb"), memory_needed_gb = m.get("memory_needed_gb"))
        record(**row)
        log("MEM", m["id"], ctx, "avail drop MiB", before["MemAvailable"] - loaded["MemAvailable"],
            before["MemAvailable"] - used["MemAvailable"], "anon", loaded["RssAnon"], used["RssAnon"],
            "shmem", used["RssShmem"], "file", used["RssFile"])
    unload(m)
    return ok


def run_maxctx(want, cap = "262144"):
    """1.0.18 refuses a context above the model's maximum: load at the largest one Unsloth Studio offers, and above it."""
    m = pick(models(), want)
    if m is None or not pull(m):
        return False
    m = pick(models(), want)
    top = m.get("max_context_length")
    good = True
    for label, ctx in (("offered_max", min(int(top or 65536), int(cap))), ("above_max", int(top or 65536) * 2)):
        r = load_ctx(m, ctx)
        c = chat(m["id"], [{"role": "user", "content": "Say hi."}], 16, enable_thinking = False) if r["ok"] else {}
        record(model = m["id"], test = f"ctx_{label}", reported_max = top, ctx = ctx, ok = r["ok"], chat_ok = c.get("ok"),
               detail = {k: r["body"].get(k) for k in ("context_length", "max_seq_length", "max_context_length")} if r["ok"] else r)
        log("CTX", label, m["id"], "reported max", top, "asked", ctx, "load", r["ok"], "chat", c.get("ok"))
        if label == "offered_max":
            good = r["ok"] and bool(c.get("ok"))
        unload(m)
    return good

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
    fn = {"enable": enable, "chat": run_chat, "spec": run_spec, "specbase": run_spec_base, "prefill": run_prefill_only, "mem": run_mem, "maxctx": run_maxctx}[cmd]
    try:
        ok = fn(*args)
    except Exception as e:
        log("crashed", cmd, args, repr(e)[:600])
        ok = False
    with open(OUT / f"{TAG}-results.txt", "a") as f:
        f.write(f"{cmd} {' '.join(args)} -> {'OK' if ok else 'FAIL'}\n")
    sys.exit(0 if ok else 1)
