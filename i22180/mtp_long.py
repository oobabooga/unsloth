#!/usr/bin/env python3
"""Issue 22180 repro: llama-server Vulkan, Qwen4-35B-A3B with its MTP head, -c 1048576 --parallel 2,
two concurrent long requests, with and without --spec-draft-type-k/v q8_0 (the only difference).

Observes only: per arm the exit code, crash time, depth reached per slot, timings, log lines, WER events.
Every text file is read and written as UTF-8.
"""
import argparse
import concurrent.futures as cf
import glob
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

REV = "85a51187d937d87d799be9a10fa30732ee31432c"
HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/" + REV + "/UD-Q4_K_XL/"
MODEL_FILES = [("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144),
               ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240)]
TAG = "b13042-mix-589382b"
BIN_URL = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-vulkan.zip" % (TAG, TAG)

COMMON = ["-c", "1048576", "--parallel", "2", "-ngl", "999", "--flash-attn", "on",
          "-ctk", "q8_0", "-ctv", "q8_0", "--spec-type", "draft-mtp", "--ctx-checkpoints", "1",
          "-b", "2048", "-ub", "512", "--jinja", "--metrics"]
ARMS = {
    "draft_q8_0": COMMON + ["--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0"],
    "draft_f16": COMMON,
}
KEY = [r"GGML_ASSERT", r"error", r"Error", r"failed", r"abort", r"exception", r"ggml_vulkan: \d", r"llama_kv_cache",
       r"n_ctx", r"draft", r"spec", r"mtp", r"MTP", r"buffer size", r"out of memory", r"n_seq_max", r"flash_attn",
       r"memory", r"checkpoint"]


def log(msg):
    print("[mtp_long %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def fetch(url, dest, size=None):
    if size and os.path.exists(dest) and os.path.getsize(dest) == size:
        return "cached " + os.path.basename(dest)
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


def prep(work):
    os.makedirs(os.path.join(work, "models"), exist_ok=True)
    with cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch, HF + fn, os.path.join(work, "models", fn), size) for fn, size in MODEL_FILES]
        z = os.path.join(work, "vk.zip")
        fb = ex.submit(fetch, BIN_URL, z)
        res = [f.result() for f in futs] + [fb.result()]
    for r in res:
        log(r)
    d = os.path.join(work, "vk")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(d)
    for root, _, fs in os.walk(d):
        if "llama-server.exe" in fs or "llama-server" in fs:
            return root, os.path.join(work, "models", MODEL_FILES[0][0]), res
    raise SystemExit("no llama-server in the zip")


def http(url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8", "replace") or "{}")
    except urllib.error.HTTPError as ex:
        raise RuntimeError("HTTP %s: %s" % (ex.code, ex.read().decode("utf-8", "replace")[:300]))


def corpus():
    """Deterministic public text: this Python's own stdlib sources, sorted."""
    lib = os.path.dirname(os.__file__)
    files = sorted(glob.glob(os.path.join(lib, "**", "*.py"), recursive=True))
    parts = []
    for f in files:
        if "site-packages" in f or "test" in f.lower():
            continue
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                parts.append("# file: %s\n%s\n" % (os.path.relpath(f, lib), fh.read()))
        except OSError:
            pass
    return "".join(parts)


def n_tokens(base, text):
    _, js = http(base + "/tokenize", {"content": text}, timeout=600)
    return len(js.get("tokens") or [])


def win_events(since):
    if os.name != "nt":
        return []
    mins = max(1, int((time.time() - since) / 60) + 2)
    ps = ("$t=(Get-Date).AddMinutes(-%d); Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=$t} "
          "-ErrorAction SilentlyContinue | Where-Object { $_.Id -eq 1000 -or $_.Id -eq 1001 } | Select-Object -First 4 "
          "| ForEach-Object { '----- ' + $_.Id + ' ' + $_.ProviderName; $_.Message }") % mins
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=90)
        return [l.strip() for l in r.stdout.decode("utf-8", "replace").splitlines() if l.strip()][:60]
    except Exception as ex:  # noqa: BLE001
        return ["event query failed %r" % (ex,)]


def run_arm(name, bindir, model, text, ns, out):
    args = [os.path.join(bindir, "llama-server.exe" if os.name == "nt" else "llama-server"), "-m", model] + ARMS[name] + [
        "--host", "127.0.0.1", "--port", str(ns.port)]
    logf = os.path.join(out, "%s_%s.log" % (ns.label, name))
    lf = open(logf, "w", encoding="utf-8", errors="replace")
    lf.write("$ " + " ".join(args) + "\n")
    lf.flush()
    env = dict(os.environ)
    env["PATH"] = bindir + os.pathsep + env.get("PATH", "")
    t0 = time.time()
    p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=bindir)
    row = {"arm": name, "label": ns.label, "args": ARMS[name], "rounds": [], "healthy": False}
    base = "http://127.0.0.1:%d" % ns.port
    while time.time() - t0 < 1800 and p.poll() is None:
        try:
            if http(base + "/health", timeout=5)[0] == 200:
                row["healthy"] = True
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    row["load_s"] = round(time.time() - t0, 1)
    log("%s healthy=%s load %.0f s" % (name, row["healthy"], row["load_s"]))
    deadline = t0 + ns.arm_minutes * 60
    if row["healthy"]:
        # Calibrate chars per token on a slice, then cut two distinct slot texts to the target depth.
        sample = text[:400000]
        cpt = len(sample) / max(1, n_tokens(base, sample))
        half = len(text) // 2
        prompts = [text[:half], text[half:]]
        cur = ["", ""]
        for rnd, depth in enumerate(ns.depths):
            if p.poll() is not None or time.time() > deadline:
                break
            want = int(depth * cpt)
            # Extend each slot's prompt (previous prompt + its generation + more corpus): a pure prefix extension.
            for s in range(2):
                extra = prompts[s][len(cur[s]):want] if rnd == 0 else prompts[s][ns.src_pos[s]:ns.src_pos[s] + max(0, want - len(cur[s]))]
                if rnd == 0:
                    ns.src_pos[s] = want
                else:
                    ns.src_pos[s] += len(extra)
                cur[s] = cur[s] + extra
            results = [None, None]

            def go(s):
                t1 = time.time()
                r = {"slot": s, "prompt_chars": len(cur[s])}
                try:
                    st, js = http(base + "/completion", {"prompt": cur[s], "n_predict": ns.n_predict, "temperature": 0.0,
                                                          "cache_prompt": True, "id_slot": s},
                                  timeout=max(60, deadline - time.time() + 600))
                    r["status"] = st
                    r["timings"] = js.get("timings")
                    r["tokens_evaluated"] = js.get("tokens_evaluated")
                    r["tokens_predicted"] = js.get("tokens_predicted")
                    r["stop_type"] = js.get("stop_type")
                    gen = js.get("content") or ""
                    r["gen_head"] = gen[:80]
                    cur[s] = cur[s] + gen
                except Exception as ex:  # noqa: BLE001
                    r["error"] = repr(ex)[:300]
                r["wall_s"] = round(time.time() - t1, 1)
                r["t_end_s"] = round(time.time() - t0, 1)
                results[s] = r

            ths = [threading.Thread(target=go, args=(s,)) for s in range(2)]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            row["rounds"].append({"round": rnd, "target_depth": depth, "results": results, "alive": p.poll() is None})
            log("%s round %d depth %d -> %s" % (name, rnd, depth, json.dumps(
                [{k: (r or {}).get(k) for k in ("tokens_evaluated", "tokens_predicted", "error", "wall_s")} for r in results])))
    row["crashed"] = p.poll() is not None
    row["crash_after_s"] = round(time.time() - t0, 1) if row["crashed"] else None
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=60)
    row["rc"] = p.returncode
    row["rc_hex"] = hex(p.returncode & 0xFFFFFFFF) if isinstance(p.returncode, int) else None
    lf.close()
    with open(logf, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()
    row["key"] = [l.strip()[:300] for l in txt.splitlines() if any(re.search(k, l) for k in KEY)][-120:]
    row["tail"] = txt.splitlines()[-60:]
    if row["crashed"]:
        time.sleep(3)
        row["win_events"] = win_events(t0)
    row["wall_s"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "rows.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    log("%s DONE crashed=%s rc=%s %s" % (name, row["crashed"], row["rc"], row["rc_hex"]))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--order", default="draft_q8_0,draft_f16")
    ap.add_argument("--depths", default="170000,260000")
    ap.add_argument("--n-predict", type=int, default=1536)
    ap.add_argument("--arm-minutes", type=float, default=100)
    ap.add_argument("--port", type=int, default=18093)
    ap.add_argument("--bindir", default="", help="local smoke: skip the download")
    ap.add_argument("--model", default="")
    ap.add_argument("--smoke-args", default="", help="local smoke: replace COMMON (space separated)")
    ns = ap.parse_args()
    ns.depths = [int(x) for x in ns.depths.split(",")]
    ns.src_pos = [0, 0]
    os.makedirs(ns.out, exist_ok=True)
    if ns.bindir:
        bindir, model, prep_res = ns.bindir, ns.model, ["local"]
        if ns.smoke_args:
            ARMS["draft_q8_0"] = ns.smoke_args.split() + ["--spec-draft-type-k", "q8_0", "--spec-draft-type-v", "q8_0"]
            ARMS["draft_f16"] = ns.smoke_args.split()
    else:
        bindir, model, prep_res = prep(ns.work)
    with open(os.path.join(ns.out, "prep.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(prep_res) + "\n")
    r = subprocess.run([os.path.join(bindir, "llama-server.exe" if os.name == "nt" else "llama-server"), "--list-devices"], capture_output=True, timeout=120, cwd=bindir)
    log("devices:\n" + (r.stdout + r.stderr).decode("utf-8", "replace")[-1500:])
    text = corpus()
    log("corpus chars %d" % len(text))
    for name in ns.order.split(","):
        ns.src_pos = [0, 0]
        run_arm(name, bindir, model, text, ns, ns.out)
        time.sleep(20)


if __name__ == "__main__":
    sys.exit(main())
