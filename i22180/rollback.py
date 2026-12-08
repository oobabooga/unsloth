#!/usr/bin/env python3
"""Issue 22180, round 3: Studio 2026.12.4's own llama-server argv (built by its backend on this host), Qwen4-35B-A3B
MTP, -c 1048576 --parallel 2, and a rollback-heavy agent workload on 2 slots up to ~240K tokens per slot.

Arms: "q8_mirror" = the argv Studio built (expected to carry --spec-draft-type-k/v q8_0), "f16" = the same argv with
only the draft cache type flags removed. Observes only: exit code, crash time, turn/mode at the crash, depth, log tail.
"""
import argparse
import concurrent.futures as cf
import glob
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile

PY = sys.executable
REV = "85a51187d937d87d799be9a10fa30732ee31432c"
HFB = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + REV + "/"
MODELS = {
    "Q6_K_XL": ("UD-Q6_K_XL", ["Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"]),
    "Q4_K_XL": ("UD-Q4_K_XL", ["Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"]),
}
TAG = "b13042-mix-589382b"
BIN_URL = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-vulkan.zip" % (TAG, TAG)
STUDIO_TAG = "v0.1.930-beta"  # unsloth 2026.12.4
DEPS = ["httpx", "structlog", "fastapi", "packaging", "pyyaml", "psutil", "gguf", "numpy"]
DRAFT_FLAGS = {"--spec-draft-type-k", "--spec-draft-type-v", "-ctkd", "-ctvd", "--cache-type-k-draft", "--cache-type-v-draft"}
KEY = [r"GGML_ASSERT", r" E ", r"error", r"exception", r"abort", r"failed", r"restor", r"checkpoint", r"draft acceptance",
       r"n_ctx_slot", r"kv_unified", r"llama_kv_cache", r"ggml_vulkan: 0", r"model buffer size", r"MTP", r"cancel"]


def log(msg):
    print("[rollback %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def fetch(url, dest):
    t0 = time.time()
    err = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=180) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 16 << 20)
            return "ok %s %d bytes %.0f s" % (os.path.basename(dest), os.path.getsize(dest), time.time() - t0)
        except Exception as ex:  # noqa: BLE001
            err = repr(ex)
            time.sleep(10 * (attempt + 1))
    return "FAILED %s: %s" % (os.path.basename(dest), err)


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, timeout=kw.pop("timeout", 1800), **kw)
    return r.returncode, (r.stdout + r.stderr).decode("utf-8", "replace")


def prep(work, quant, notes):
    md = os.path.join(work, "models")
    os.makedirs(md, exist_ok=True)
    sub, files = MODELS[quant]
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch, HFB + sub + "/" + fn, os.path.join(md, fn)) for fn in files]
        z = os.path.join(work, "vk.zip")
        fb = ex.submit(fetch, BIN_URL, z) if not os.path.exists(os.path.join(work, "vk")) else None
        # Studio backend at the released tag + a tiny venv for its command builder
        src = os.path.join(work, "studio_src")
        fg = ex.submit(run, ["git", "clone", "-q", "--depth", "1", "--branch", STUDIO_TAG, "--filter=blob:none", "--sparse",
                              "https://github.com/unslothai/unsloth.git", src])
        venv = os.path.join(work, "venv")
        fv = ex.submit(lambda: (run([PY, "-m", "venv", venv]),
                                run([os.path.join(venv, "Scripts", "python.exe"), "-m", "pip", "install", "-q"] + DEPS)))
        for f in futs:
            notes.append(f.result())
        if fb:
            notes.append(fb.result())
            with zipfile.ZipFile(z) as zf:
                zf.extractall(os.path.join(work, "vk"))
        notes.append("git clone: %r" % (fg.result(),))
        notes.append("sparse: %r" % (run(["git", "-C", src, "sparse-checkout", "set", "studio/backend"]),))
        notes.append("venv: %r" % (fv.result(),))
    server = None
    for root, _, fs in os.walk(os.path.join(work, "vk")):
        if "llama-server.exe" in fs:
            server = os.path.join(root, "llama-server.exe")
    return server, os.path.join(md, files[0]), os.path.join(src, "studio", "backend"), os.path.join(venv, "Scripts", "python.exe")


def strip_draft(cmd):
    out, skip = [], False
    for t in cmd:
        if skip:
            skip = False
            continue
        if t in DRAFT_FLAGS:
            skip = True
            continue
        if t.split("=", 1)[0] in DRAFT_FLAGS and "=" in t:
            continue
        out.append(t)
    return out


def set_port(cmd, port):
    cmd = list(cmd)
    i = cmd.index("--port")
    cmd[i + 1] = str(port)
    return cmd


def corpus():
    lib = os.path.dirname(os.__file__)
    parts = []
    for f in sorted(glob.glob(os.path.join(lib, "**", "*.py"), recursive=True)):
        if "site-packages" in f or "test" in f.lower():
            continue
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                parts.append("# file: %s\n%s\n" % (os.path.relpath(f, lib), fh.read()))
        except OSError:
            pass
    return "".join(parts)


class Client:
    def __init__(self, port, key):
        self.port = port
        self.key = key

    def headers(self):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        return h

    def get(self, path, timeout=10):
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), headers=self.headers())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")

    def post(self, path, body, timeout=600):
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path), data=json.dumps(body).encode("utf-8"),
                                     headers=self.headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode("utf-8", "replace") or "{}")
        except urllib.error.HTTPError as ex:
            raise RuntimeError("HTTP %s: %s" % (ex.code, ex.read().decode("utf-8", "replace")[:300]))

    def chat_stream(self, body, cancel_after=None, timeout=7200):
        """Streams one chat completion; cancel_after = (n_deltas, seconds) closes the socket mid generation."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        b = dict(body)
        b["stream"] = True
        b["stream_options"] = {"include_usage": True}
        conn.request("POST", "/v1/chat/completions", json.dumps(b).encode("utf-8"), self.headers())
        resp = conn.getresponse()
        if resp.status != 200:
            txt = resp.read().decode("utf-8", "replace")[:300]
            conn.close()
            raise RuntimeError("HTTP %s: %s" % (resp.status, txt))
        content, reasoning, tool_calls, usage, timings, finish = [], [], {}, None, None, None
        n_delta, t_first = 0, None
        t0 = time.time()
        cancelled = False
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                js = json.loads(data)
            except ValueError:
                continue
            usage = js.get("usage") or usage
            timings = js.get("timings") or timings
            for ch in js.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    content.append(d["content"])
                if d.get("reasoning_content"):
                    reasoning.append(d["reasoning_content"])
                for tc in d.get("tool_calls") or []:
                    slot = tool_calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
                n_delta += 1
                if t_first is None:
                    t_first = time.time() - t0
            if cancel_after and t_first is not None and (n_delta >= cancel_after[0] or time.time() - t0 - t_first >= cancel_after[1]):
                cancelled = True
                break
        try:
            conn.sock.shutdown(2)
        except Exception:  # noqa: BLE001
            pass
        conn.close()
        return {"content": "".join(content), "reasoning": "".join(reasoning), "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
                "usage": usage, "timings": timings, "finish": finish, "cancelled": cancelled, "n_delta": n_delta,
                "ttft_s": round(t_first, 1) if t_first else None, "wall_s": round(time.time() - t0, 1)}


TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file from the project and return its text.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
MODES = ["append", "edit_last_user", "cancel_resend", "regenerate", "append", "cancel_resend", "edit_last_user", "append"]


def converse(s, cli, text, cpt, ns, deadline, proc, rec, stop_evt):
    half = len(text) // 2
    src = text[half * s: half * (s + 1)]
    pos = int(ns.depth0 * cpt)
    sysmsg = {"role": "system", "content": "You are a coding assistant. Use read_file to look at files when asked, then answer briefly."}
    first = {"role": "user", "content": "Project dump follows.\n\n" + src[:pos] +
             "\n\nCall read_file on 'notes_%d.txt', then explain what the last file above does in two sentences." % s}
    msgs = [sysmsg, first]
    est = ns.depth0
    turn = 0
    while time.time() < deadline and not stop_evt.is_set() and proc.poll() is None and est < ns.depth_max:
        mode = MODES[turn % len(MODES)] if turn > 0 else "append"
        body = {"messages": msgs, "tools": TOOLS, "max_tokens": ns.max_tokens, "temperature": 0.7, "top_p": 0.95,
                "seed": 1000 * s + turn}
        r = {"slot": s, "turn": turn, "mode": mode, "est_tokens": est, "t_start": round(time.time() - rec["t0"], 1)}
        try:
            if mode == "cancel_resend":
                a = cli.chat_stream(body, cancel_after=(ns.cancel_deltas, 25))
                r["cancelled_first"] = {k: a[k] for k in ("cancelled", "n_delta", "ttft_s", "wall_s")}
                time.sleep(1.0)
            if mode == "regenerate":
                a = cli.chat_stream(body)
                r["first_gen"] = {k: a[k] for k in ("finish", "n_delta", "wall_s")}
                body["seed"] += 7
            res = cli.chat_stream(body)
            r.update({k: res[k] for k in ("finish", "cancelled", "n_delta", "ttft_s", "wall_s", "usage")})
            t = res.get("timings") or {}
            r["timings"] = {k: t.get(k) for k in ("prompt_n", "cache_n", "prompt_per_second", "predicted_n", "predicted_per_second",
                                                    "draft_n", "draft_n_accepted")}
            r["n_tool_calls"] = len(res["tool_calls"])
            if res.get("usage") and res["usage"].get("prompt_tokens"):
                est = int(res["usage"]["prompt_tokens"])
            # Agent-style history: reasoning dropped, so the next prompt diverges from what the slot cached.
            am = {"role": "assistant", "content": res["content"] or ""}
            if res["tool_calls"]:
                am["tool_calls"] = [{"id": tc["id"] or "call_%d_%d_%d" % (s, turn, i), "type": "function",
                                     "function": {"name": tc["name"] or "read_file", "arguments": tc["args"] or "{}"}}
                                    for i, tc in enumerate(res["tool_calls"])]
            chunk = src[pos: pos + int(ns.chunk * cpt)]
            pos += len(chunk)
            if mode == "edit_last_user" and msgs[-1]["role"] == "user" and len(msgs) > 2:
                # The user edits their last message: the prompt diverges inside the cached prefix.
                msgs[-1] = {"role": "user", "content": msgs[-1]["content"][: max(0, len(msgs[-1]["content"]) - 2000)] +
                            "\n(edited) Look again and list two functions defined above."}
                r["edited"] = True
            else:
                msgs.append(am)
                if res["tool_calls"]:
                    for tc in am["tool_calls"]:
                        msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": chunk})
                else:
                    msgs.append({"role": "user", "content": "More of the project:\n\n" + chunk + "\n\nCall read_file on 'next_%d.txt'." % turn})
                est += int(len(chunk) / cpt)
        except Exception as ex:  # noqa: BLE001
            r["error"] = repr(ex)[:300]
        r["t_end"] = round(time.time() - rec["t0"], 1)
        r["server_alive"] = proc.poll() is None
        with rec["lock"]:
            rec["turns"].append(r)
        log("slot %d turn %d %s est %d alive=%s %s" % (s, turn, mode, est, r["server_alive"],
                                                       json.dumps({k: r.get(k) for k in ("timings", "error", "finish", "n_tool_calls")})[:400]))
        turn += 1
        if not r["server_alive"]:
            break


def run_arm(name, cmd, env_delta, key, text, ns, out, logdir):
    cmd = set_port(cmd, ns.port)
    logf = os.path.join(logdir, "%s_%s_server.log" % (ns.label, name))
    lf = open(logf, "w", encoding="utf-8", errors="replace")
    lf.write("$ " + " ".join(cmd) + "\n")
    lf.flush()
    env = dict(os.environ)
    env.update(env_delta or {})
    t0 = time.time()
    if ns.local:
        env["LD_LIBRARY_PATH"] = os.path.dirname(cmd[0])
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=os.path.dirname(cmd[0]))
    cli = Client(ns.port, key)
    rec = {"arm": name, "label": ns.label, "cmd": cmd, "turns": [], "lock": threading.Lock(), "t0": t0, "healthy": False}
    while time.time() - t0 < 1800 and p.poll() is None:
        try:
            if cli.get("/health", timeout=5)[0] == 200:
                rec["healthy"] = True
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    rec["load_s"] = round(time.time() - t0, 1)
    log("%s healthy=%s load %.0f s" % (name, rec["healthy"], rec["load_s"]))
    if rec["healthy"]:
        sample = text[:300000]
        try:
            _, js = cli.post("/tokenize", {"content": sample})
            cpt = len(sample) / max(1, len(js.get("tokens") or []))
        except Exception as ex:  # noqa: BLE001
            log("tokenize failed %r, assuming 3.3 chars/token" % (ex,))
            cpt = 3.3
        rec["chars_per_token"] = round(cpt, 3)
        deadline = t0 + ns.arm_minutes * 60
        stop_evt = threading.Event()
        ths = [threading.Thread(target=converse, args=(s, cli, text, cpt, ns, deadline, p, rec, stop_evt), daemon=True) for s in range(2)]
        for t in ths:
            t.start()
        for t in ths:
            while t.is_alive():
                t.join(timeout=10)
                if p.poll() is not None:
                    stop_evt.set()
                    break
    rec["crashed"] = p.poll() is not None
    rec["crash_after_s"] = round(time.time() - t0, 1) if rec["crashed"] else None
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=60)
    rec["rc"] = p.returncode
    rec["rc_hex"] = hex(p.returncode & 0xFFFFFFFF) if isinstance(p.returncode, int) else None
    lf.close()
    # Verbose server logs can be large: keep a grep + tail in the artifact.
    keep, tail = [], []
    with open(logf, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if any(re.search(k, line) for k in KEY):
                keep.append(line.rstrip()[:300])
                if len(keep) > 4000:
                    keep = keep[-2000:]
            tail.append(line.rstrip()[:400])
            if len(tail) > 400:
                tail = tail[-200:]
    rec["key"] = keep[-600:]
    rec["tail"] = tail[-200:]
    rec["log_bytes"] = os.path.getsize(logf)
    if rec["crashed"] and os.name == "nt":
        time.sleep(3)
        ps = ("$t=(Get-Date).AddMinutes(-%d); Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=$t} -ErrorAction "
              "SilentlyContinue | Where-Object { $_.Id -eq 1000 -or $_.Id -eq 1001 } | Select-Object -First 4 | ForEach-Object "
              "{ '----- ' + $_.Id; $_.Message }") % (int((time.time() - t0) / 60) + 2)
        rec["win_events"] = run(["powershell", "-NoProfile", "-Command", ps], timeout=90)[1].splitlines()[:60]
    rec["wall_s"] = round(time.time() - t0, 1)
    rec.pop("lock")
    with open(os.path.join(out, "rows.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    log("%s DONE crashed=%s rc=%s %s turns=%d" % (name, rec["crashed"], rec["rc"], rec["rc_hex"], len(rec["turns"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--order", default="q8_mirror,f16")
    ap.add_argument("--depth0", type=int, default=150000)
    ap.add_argument("--depth-max", type=int, default=240000)
    ap.add_argument("--chunk", type=int, default=9000)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--cancel-deltas", type=int, default=120)
    ap.add_argument("--arm-minutes", type=float, default=95)
    ap.add_argument("--port", type=int, default=18094)
    ap.add_argument("--local", default="", help="smoke: server,model,backend,venv_python (skips the downloads)")
    ns = ap.parse_args()
    os.makedirs(ns.out, exist_ok=True)
    logdir = os.path.join(ns.work, "srvlogs")
    os.makedirs(logdir, exist_ok=True)
    notes = []
    free_gb = shutil.disk_usage(ns.work).free / 2 ** 30
    try:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong), ("b", ctypes.c_ulonglong),
                        ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong), ("e", ctypes.c_ulonglong)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        ram_gb = ms.ullTotalPhys / 2 ** 30
    except Exception:  # noqa: BLE001
        ram_gb = -1
    quant = "Q6_K_XL" if free_gb > 70 else "Q4_K_XL"
    notes.append("disk free %.0f GB, RAM %.0f GB -> %s" % (free_gb, ram_gb, quant))
    log(notes[-1])
    if ns.local:
        server, model, backend, vpy = ns.local.split(",")
    else:
        server, model, backend, vpy = prep(ns.work, quant, notes)
    notes.append("devices: " + run([server, "--list-devices"], cwd=os.path.dirname(server), timeout=120)[1][-1200:])
    # Studio 2026.12.4's own command for the reporter's settings.
    sc = os.path.join(ns.out, "studio_cmd.json")
    rc, txt = run([vpy, os.path.join(os.path.dirname(os.path.abspath(__file__)), "studio_cmd.py"), "--backend", backend,
                   "--server", server, "--model", model, "--out", sc], timeout=900)
    notes.append("studio_cmd rc=%s %s" % (rc, txt[-3000:]))
    with open(os.path.join(ns.out, "prep.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(notes) + "\n")
    log("\n".join(notes[-3:]))
    with open(sc, "r", encoding="utf-8") as f:
        built = json.load(f)
    cmd = built.get("cmd")
    if not cmd:
        raise SystemExit("Studio built no command")
    emitted = [t for t in cmd if t in DRAFT_FLAGS]
    log("Studio emitted draft flags: %s" % emitted)
    key = None
    if "--api-key-file" in cmd:
        with open(cmd[cmd.index("--api-key-file") + 1], "r", encoding="utf-8") as f:
            key = f.read().strip()
    if ns.local:  # smoke model has no MTP head
        i = cmd.index("--spec-type")
        cmd = cmd[:i] + cmd[i + 2:]
    arms = {"q8_mirror": cmd, "f16": strip_draft(cmd)}
    if not emitted:
        # Studio did not mirror on this host: add the pair by hand so the A/B still tests the draft type; recorded.
        arms["q8_mirror"] = cmd + ["--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0"]
    with open(os.path.join(ns.out, "arms.json"), "w", encoding="utf-8") as f:
        json.dump({"studio_emitted_draft_flags": emitted, "quant": quant, "arms": arms}, f, indent=1)
    text = corpus()
    for name in ns.order.split(","):
        run_arm(name, arms[name], built.get("env_delta"), key, text, ns, ns.out, logdir)
        time.sleep(20)


if __name__ == "__main__":
    sys.exit(main())
