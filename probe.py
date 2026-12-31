"""FastFlowLM 1.0.18 pin probe (LeoBorcherding/unsloth studio-npu-flm-1018). env: BASE, PW, OUT, TAG. argv: cmd [args]"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ["BASE"].rstrip("/")
OUT = Path(os.environ["OUT"])
OUT.mkdir(parents = True, exist_ok = True)
TAG = os.environ.get("TAG", "x")
TOKEN = None


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{TAG}]", *a, flush = True)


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


def status(label = ""):
    relogin()
    st = call("GET", "/api/npu/status")
    keep = {k: st.get(k) for k in ("supported", "runtime_installed", "ready", "state", "upgrade_pending",
                                   "versions", "loaded_model", "error")}
    log("status", label, json.dumps(keep))
    return st


def pick(models, want):
    for m in models:
        if want in m["id"].lower() and "hipep" not in m["id"].lower():
            return m
    return None


def models():
    relogin()
    return call("GET", "/api/npu/models")["models"]


def cmd_enable():
    relogin()
    t0 = time.time()
    r = safe("POST", "/api/npu/enable", {}, 1800)
    log("enable", "ok" if r["ok"] else json.dumps(r)[:600], f"{time.time() - t0:.0f}s")
    status("after-enable")
    return r["ok"]


def cmd_pull(want):
    ms = models()
    m = pick(ms, want)
    if m is None:
        log("no model matching", want, "of", [x["id"] for x in ms][:60])
        return False
    log("model", m["id"], "downloaded", m.get("downloaded"), "keys", sorted(m)[:30])
    if m.get("downloaded"):
        return True
    relogin()
    t0 = time.time()
    resp = call("POST", f"/api/npu/models/{m['id']}/download", None, timeout = 7200, stream = True)
    ok = False
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("data:"):
            ev = json.loads(line[5:])
            if ev.get("event") in ("complete", "error", "cancelled"):
                ok = ev.get("event") == "complete"
                log("pull", m["id"], ev.get("event"), ev.get("error"), f"{time.time() - t0:.0f}s")
                break
    return ok


def cmd_loadchat(want, ctx = "4096"):
    m = pick(models(), want)
    if m is None or not m.get("downloaded"):
        log("not downloaded", want, m and m.get("downloaded"))
        return False
    log("before load: downloaded", m.get("downloaded"))
    relogin()
    t0 = time.time()
    r = safe("POST", "/api/inference/load", {"model_path": f"lemonade:{m['id']}", "max_seq_length": int(ctx)}, 3600)
    log("load", m["id"], "ok" if r["ok"] else json.dumps(r)[:800], f"{time.time() - t0:.0f}s")
    status("after-load")
    if not r["ok"]:
        return False
    relogin()
    t0 = time.time()
    c = safe("POST", "/v1/chat/completions", {
        "model": f"lemonade:{m['id']}", "messages": [{"role": "user", "content": "Name three primary colors. One line."}],
        "max_tokens": 64, "temperature": 0, "stream": False, "enable_thinking": False}, 1800)
    secs = time.time() - t0
    if c["ok"]:
        b = c["body"]
        u = b.get("usage") or {}
        log("chat", m["id"], repr(b["choices"][0]["message"]["content"][:200]), json.dumps(u), f"{secs:.1f}s")
    else:
        log("chat failed", json.dumps(c)[:800])
    relogin()
    safe("POST", "/api/inference/unload", {"model_path": f"lemonade:{m['id']}"}, 300)
    return c["ok"]


def one_chat(mid, prompt, max_tokens):
    relogin()
    c = safe("POST", "/v1/chat/completions", {
        "model": f"lemonade:{mid}", "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens, "temperature": 0, "stream": False, "enable_thinking": False}, 1800)
    if not c["ok"]:
        log("chat failed", json.dumps(c)[:600])
        return None
    return c["body"].get("usage") or {}


LONG = " ".join(["The lighthouse keeper logged the wind, the swell, the ships that passed and the lamp oil used each night."] * 90)


def cmd_bench(want, reps = "3", max_tokens = "256", ctx = "4096", long_prompt = "0"):
    m = pick(models(), want)
    if m is None or not m.get("downloaded"):
        log("not downloaded", want)
        return False
    relogin()
    r = safe("POST", "/api/inference/load", {"model_path": f"lemonade:{m['id']}", "max_seq_length": int(ctx)}, 3600)
    if not r["ok"]:
        log("load failed", json.dumps(r)[:600])
        return False
    st = status("bench")
    prompt = "Write a long, detailed story about a lighthouse keeper and a storm. Keep going for several paragraphs."
    if long_prompt == "1":
        prompt = LONG + "\n\nContinue this log as a story for several paragraphs."
    one_chat(m["id"], "Say hi.", 16)
    rows = []
    for i in range(int(reps)):
        u = one_chat(m["id"], prompt, int(max_tokens))
        if u is None:
            return False
        rows.append((u.get("completion_tokens"), u.get("decoding_speed_tps"), u.get("prefill_speed_tps")))
        log("BENCH", (st.get("versions") or {}).get("fastflowlm"), m["id"], f"rep{i}", "tokens", u.get("completion_tokens"),
            "decode_tps", round(u.get("decoding_speed_tps") or 0, 2), "prefill_tps", round(u.get("prefill_speed_tps") or 0, 2), "prompt_tokens", u.get("prompt_tokens"))
    relogin()
    safe("POST", "/api/inference/unload", {"model_path": f"lemonade:{m['id']}"}, 300)
    return True


def cmd_catalog(*_):
    ms = models()
    ids = [m["id"] for m in ms]
    log("catalog", len(ids), "chat models")
    bad = [i for i in ids if any(k in i.lower() for k in ("reranker", "embed", "parakeet", "whisper", "sweep-next-edit", "tts", "asr"))]
    log("CATALOG non-chat listed:", bad or "none")
    log("CATALOG ids", ids)
    for m in ms:
        if "gemma4-it-26b" in m["id"].lower() or "qwen4-35b-a3b" in m["id"].lower():
            log("CATALOG", m["id"], "max_context_length", m.get("max_context_length"), "fits", m.get("fits_memory"))
    return not bad


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "status":
        status(*args)
        ok = True
    else:
        ok = {"enable": cmd_enable, "pull": cmd_pull, "loadchat": cmd_loadchat, "bench": cmd_bench, "catalog": cmd_catalog}[cmd](*args)
    with open(OUT / f"{TAG}-results.txt", "a") as f:
        f.write(f"{cmd} {' '.join(args)} -> {'OK' if ok else 'FAIL'}\n")
    sys.exit(0 if ok else 1)
