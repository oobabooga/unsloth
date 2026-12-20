#!/usr/bin/env python3
"""Stdlib-only Studio probe: wait for /api/health, log in, load a public GGUF, one chat completion.

usage: studio_chat.py BASE_URL PASSWORD OUT_JSON [--repo R] [--variant V]
Exit 0 only when the chat returned non-empty content.
"""
import json, sys, time, secrets, urllib.request, urllib.error

base, pw, out = sys.argv[1], sys.argv[2], sys.argv[3]
args = sys.argv[4:]
repo = args[args.index("--repo") + 1] if "--repo" in args else "unsloth/Qwen3-0.6B-GGUF"
variant = args[args.index("--variant") + 1] if "--variant" in args else "Q4_K_M"
res = {"base": base, "repo": repo, "variant": variant}


def save():
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)


def call(path, payload=None, token=None, timeout=60):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(base + path, data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def log(*a):
    print("[studio_chat]", *a, flush=True)


t0 = time.time()
health = None
while time.time() - t0 < 900:
    try:
        health = call("/api/health", timeout=5)
        break
    except Exception:
        time.sleep(3)
res["health"] = health
res["health_s"] = round(time.time() - t0, 1)
log("health", health, res["health_s"], "s")
if health is None:
    res["error"] = "no /api/health in 900 s"; save(); sys.exit(1)

tok = None
for i in range(30):
    try:
        tok = call("/api/auth/login", {"username": "unsloth", "password": pw})
        break
    except urllib.error.HTTPError as e:
        res["login_error"] = f"HTTP {e.code} {e.read()[:300]!r}"
        time.sleep(5)
if tok is None:
    save(); log("login failed", res.get("login_error")); sys.exit(1)
res["must_change_password"] = tok.get("must_change_password")
token = tok["access_token"]
if tok.get("must_change_password"):
    newpw = secrets.token_urlsafe(16)
    tok = call("/api/auth/change-password", {"current_password": pw, "new_password": newpw}, token=token)
    token = tok["access_token"]
    res["password_changed"] = True
log("logged in; must_change_password was", res["must_change_password"])

t1 = time.time()
try:
    res["load_reply"] = call("/api/inference/load", {"model_path": repo, "gguf_variant": variant}, token=token, timeout=1800)
except urllib.error.HTTPError as e:
    res["load_error"] = f"HTTP {e.code}: {e.read().decode(errors='replace')[:1500]}"
except Exception as e:
    res["load_error"] = f"{type(e).__name__}: {e}"[:1500]
st = {}
for _ in range(300):
    try:
        st = call("/api/inference/status", token=token)
    except Exception as e:
        st = {"err": str(e)}
    if st.get("loaded") or not st.get("loading"):
        break
    time.sleep(3)
res["status"] = st
res["load_s"] = round(time.time() - t1, 1)
log("load", res.get("load_error") or "ok", res["load_s"], "s; status:", json.dumps(st)[:1500])
save()

model = st.get("active_model") or st.get("model_path") or repo
if isinstance(st.get("loaded"), list) and st["loaded"]:
    model = st["loaded"][0]
elif isinstance(st.get("loaded"), str):
    model = st["loaded"]
body = {"model": model, "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
        "max_tokens": 256, "temperature": 0, "stream": False}
t2 = time.time()
try:
    chat = call("/v1/chat/completions", body, token=token, timeout=600)
except urllib.error.HTTPError as e:
    chat = {"error": f"HTTP {e.code}: {e.read().decode(errors='replace')[:1500]}"}
except Exception as e:
    chat = {"error": f"{type(e).__name__}: {e}"[:1500]}
res["chat"] = chat
res["chat_s"] = round(time.time() - t2, 1)
msg = ((chat.get("choices") or [{}])[0].get("message") or {})
content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
res["chat_content"] = content
res["ok"] = bool(content.strip())
save()
log("chat", res["chat_s"], "s:", repr(content[:400]), "usage", chat.get("usage"), chat.get("timings"))
sys.exit(0 if res["ok"] else 1)
