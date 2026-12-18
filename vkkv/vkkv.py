#!/usr/bin/env python3
"""vkkv.py: does Vulkan FA on pre-RDNA4 AMD allocate an unlogged f16 K/V copy (ctx->prealloc_x) that grows with depth?

Per arm: start llama-server, read the server process's own amdgpu memory (DRM fdinfo drm-memory-vram / -gtt, summed per
client) and the card's sysfs mem_info_*_used after load, sample it every 0.5 s while one long prompt (N tokens of
wikitext) is processed, read it again after, then stop the server and keep the logged buffer sizes + memory breakdown.
Engaged = (after - load) of the ub512 arms is about HSK*nKV*2 (K) + HSV*nKV*2 (V) bytes per cell beyond the ub128 arms.

Stdlib only, no token (HF / GitHub anonymous, sha256 checked).
  python -u vkkv.py --work DIR [--arms U512,U128,...] [--ntok 60000] [--server-bin DIR] [--model PATH]
"""
import argparse, glob, hashlib, json, os, re, signal, subprocess, sys, tarfile, threading, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-b01aa90/"
ASSET = (REL + "app-b13171-mix-b01aa90-linux-x64-vulkan.tar.gz", "a74193c2897bb6c4aedf3f27d9e22a93855ae87e5e76d2a8c635975e35b89730")
MODEL = ("https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-UD-Q4_K_XL.gguf",
         "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293")
WIKI_SHA = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
COMMON = ["-ngl", "99", "-fa", "on", "--fit", "off", "-ctk", "f16", "-ctv", "f16", "--host", "127.0.0.1"]
ARMS = {
    "U512": ["-c", "65536", "-np", "1", "-ub", "512"],
    "U128": ["-c", "65536", "-np", "1", "-ub", "128"],
    "U512b": ["-c", "65536", "-np", "1", "-ub", "512"],
    "U128b": ["-c", "65536", "-np", "1", "-ub", "128"],
    "ROWS128": ["-c", "65536", "-np", "2", "--kv-unified", "-ub", "128"],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return "have " + os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for _ in range(8):
        try:
            h = hashlib.sha256(); n = 0; t0 = time.time()
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD " + h.hexdigest(); continue
            open(dest + ".ok", "w").close()
            return "SHA_OK %s (%.2f GB in %.0f s)" % (os.path.basename(dest), n / 1e9, time.time() - t0)
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def fdinfo_mem(pid):
    """Sum drm-memory-* (KiB) over distinct DRM clients of pid. Returns dict MiB."""
    seen = {}
    for f in glob.glob("/proc/%d/fdinfo/*" % pid):
        try:
            txt = open(f).read()
        except Exception:
            continue
        if "drm-client-id" not in txt:
            continue
        cid = re.search(r"drm-client-id:\s*(\d+)", txt).group(1)
        d = {}
        for m in re.finditer(r"^(drm-(?:memory|total|resident)-[a-z0-9-]+|amd-memory-[a-z0-9-]+):\s*(\d+)\s*(KiB|MiB|B)?", txt, re.M):
            mult = {"KiB": 1 / 1024, "MiB": 1, "B": 1 / 1048576, None: 1 / 1048576}[m.group(3)]
            d[m.group(1)] = int(m.group(2)) * mult
        seen[cid] = d
    tot = {}
    for d in seen.values():
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + v
    tot["_clients"] = len(seen)
    return tot


def sysfs_mem():
    r = {}
    for p in glob.glob("/sys/class/drm/card*/device/mem_info_*_used"):
        try:
            r[p.split("/")[4] + ":" + os.path.basename(p)] = int(open(p).read()) / 1048576
        except Exception:
            pass
    return r


def snap(pid):
    return {"t": time.time(), "fd": fdinfo_mem(pid), "sys": sysfs_mem()}


def key_total(s):
    fd = s["fd"]
    v = fd.get("drm-memory-vram", fd.get("drm-total-vram", 0)) + fd.get("drm-memory-gtt", fd.get("drm-total-gtt", 0))
    return v


def http(url, body=None, timeout=7200):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        raise RuntimeError("HTTP %s %s" % (e.code, e.read().decode("utf-8", "replace")[:500]))


def run_arm(name, extra, bindir, model, text, ntok, O, port, env_extra):
    exe = os.path.join(bindir, "llama-server")
    argv = [exe, "-m", model] + COMMON + ["--port", str(port)] + extra
    lf = os.path.join(O, "server_%s.log" % name)
    env = dict(os.environ); env["LD_LIBRARY_PATH"] = bindir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env.update(env_extra)
    out = {"argv": argv[1:], "env": env_extra}
    base_sys = sysfs_mem(); out["sys_before_start"] = base_sys
    with open(lf, "w") as f:
        f.write("$ %s\n" % " ".join(argv)); f.flush()
        p = subprocess.Popen(argv, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    out["pid"] = p.pid
    try:
        t0 = time.time()
        while time.time() - t0 < 900:
            if p.poll() is not None:
                out["error"] = "server exited rc %s during load" % p.returncode; return out
            try:
                if http("http://127.0.0.1:%d/health" % port, timeout=5).get("status") == "ok":
                    break
            except Exception:
                pass
            time.sleep(1)
        else:
            out["error"] = "load timeout"; return out
        out["load_s"] = round(time.time() - t0, 1)
        time.sleep(3)
        out["after_load"] = snap(p.pid)
        try:
            toks = http("http://127.0.0.1:%d/tokenize" % port, {"content": text[:ntok * 8]})["tokens"]
            out["text_tokens"] = len(toks)
            toks = toks[:ntok]
        except Exception as e:
            out["tokenize_error"] = "%s: %s" % (type(e).__name__, e)
            toks = text[:ntok * 4]
        samples = []; stop = threading.Event()

        def sampler():
            while not stop.is_set():
                try:
                    samples.append(snap(p.pid))
                except Exception:
                    pass
                stop.wait(0.5)
        th = threading.Thread(target=sampler, daemon=True); th.start()
        t1 = time.time()
        try:
            r = http("http://127.0.0.1:%d/completion" % port, {"prompt": toks, "n_predict": 32, "temperature": 0, "top_k": 1,
                                                                "cache_prompt": False, "seed": 0})
            out["timings"] = r.get("timings"); out["content"] = r.get("content")
            out["tokens_evaluated"] = r.get("tokens_evaluated")
        except Exception as e:
            out["error"] = "completion failed: %s: %s" % (type(e).__name__, e)
        out["prompt_wall_s"] = round(time.time() - t1, 1)
        stop.set(); th.join(5)
        time.sleep(2)
        out["after_prompt"] = snap(p.pid) if p.poll() is None else None
        out["server_alive_after"] = p.poll() is None
        if samples:
            pk = max(samples, key=key_total)
            out["peak_during"] = pk; out["n_samples"] = len(samples)
            # per sysfs key peak and min free not needed on iGPU; keep peak per key
            out["sys_peak"] = {k: max(s["sys"].get(k, 0) for s in samples) for k in samples[0]["sys"]}
        a, b = out["after_load"], out.get("after_prompt") or out.get("peak_during")
        if b:
            out["delta_fd_MiB"] = round(key_total(b) - key_total(a), 1)
            out["delta_sys_MiB"] = {k: round(b["sys"].get(k, 0) - a["sys"].get(k, 0), 1) for k in a["sys"]}
    finally:
        if p.poll() is None:
            os.kill(p.pid, signal.SIGINT)
            try:
                p.wait(120)
            except subprocess.TimeoutExpired:
                os.kill(p.pid, signal.SIGKILL); p.wait(30)
        out["rc"] = p.returncode
        keys = ("buffer size", "memory_breakdown", "Vulkan0 (", "ggml_vulkan:", "n_ctx", "n_ubatch", "n_head_kv", "n_embd_head_k",
                "n_embd_head_v", "full_attention_interval", "fattn", "flash_attn", "capped", "failed", "ErrorOutOfDeviceMemory", "llama_kv_cache:")
        try:
            out["log"] = [l.rstrip()[:400] for l in open(lf, errors="replace") if any(k in l for k in keys)][:200]
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--os", default="linux")
    ap.add_argument("--arms", default="U512,U128,U512b,U128b,ROWS128"); ap.add_argument("--ntok", type=int, default=60000)
    ap.add_argument("--server-bin"); ap.add_argument("--model"); ap.add_argument("--port", type=int, default=18109)
    a = ap.parse_args()
    W = a.work; O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    res = {"arms": {}, "notes": []}
    sp = lambda: json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1)  # noqa: E731
    wiki = os.path.join(HERE, "wiki.test.raw")
    if hashlib.sha256(open(wiki, "rb").read()).hexdigest() != WIKI_SHA:
        res["notes"].append("wiki sha mismatch")
    text = open(wiki, encoding="utf-8", errors="replace").read()
    bindir = a.server_bin
    if not bindir:
        arc = os.path.join(W, "dl", os.path.basename(ASSET[0])); log(fetch(ASSET[0], arc, ASSET[1]))
        dest = os.path.join(W, "bins", "vk"); os.makedirs(dest, exist_ok=True)
        t = tarfile.open(arc); t.extractall(dest, filter="tar") if hasattr(tarfile, "data_filter") else t.extractall(dest)
        bindir = os.path.dirname(next(os.path.join(r, "llama-server") for r, _, fs in os.walk(dest) if "llama-server" in fs))
    model = a.model
    if not model:
        model = os.path.join(W, "m", os.path.basename(MODEL[0])); log(fetch(MODEL[0], model, MODEL[1]))
    env = dict(os.environ); env["LD_LIBRARY_PATH"] = bindir
    r = subprocess.run([os.path.join(bindir, "llama-server"), "--list-devices"], capture_output=True, text=True, env=env, timeout=300)
    res["devices"] = (r.stdout + r.stderr)[-3000:]; log(res["devices"])
    if "Vulkan0" not in res["devices"]:
        res["notes"].append("no Vulkan0 device: VOID"); sp(); return
    sp()
    for i, name in enumerate([x for x in a.arms.split(",") if x]):
        log("arm", name)
        try:
            res["arms"][name] = run_arm(name, ARMS[name], bindir, model, text, a.ntok, O, a.port + i, {})
        except Exception as e:
            res["arms"][name] = {"error": "harness: %s: %s" % (type(e).__name__, e)}
        x = res["arms"][name]
        log(name, "delta_fd_MiB", x.get("delta_fd_MiB"), "delta_sys", x.get("delta_sys_MiB"), "err", x.get("error"),
            "pp", (x.get("timings") or {}).get("prompt_per_second"))
        sp()
    res["done"] = True; sp(); log("done")


if __name__ == "__main__":
    main()
