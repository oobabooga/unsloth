#!/usr/bin/env python3
"""unslothai/unsloth#21835 speed: the reporter's llama-server command (Qwen3.8-27B UD-Q4_K_XL, ctx 100000, -fa 1, -ngl 999,
MTP draft n2, mmproj BF16 on CPU, image-min-tokens 1024) on prebuilt bundles, ours vs upstream ggml-org, ROCm and Vulkan.
Public assets only (GitHub releases, anonymous HF); no token. 3 rotated rounds, A/A arm, fresh server per launch.
Also records VRAM (sysfs mem_info_vram_used / gtt_used) peaks, DPM clocks and host load per launch."""
import argparse, glob, json, os, shutil, subprocess, sys, tarfile, time, urllib.request

HF = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/"
MODEL = ("Qwen3.8-27B-UD-Q4_K_XL.gguf", 17659407264)
MMPROJ = ("mmproj-BF16.gguf", 931146432)
GU = "https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-linux-x64-%s.tar.gz"
GG = "https://github.com/ggml-org/llama.cpp/releases/download/%s/llama-%s-bin-ubuntu-%s-x64.tar.gz"
BUILDS = {  # name: (tag, kind)
    "u29": ("b13029-mix-3d14997", "u"), "u99": ("b13099-mix-fd2a566", "u"), "u121": ("b13121-mix-284758d", "u"),
    "g29": ("b13029", "g"), "g141": ("b13141", "g"),
}
LOGL = []


def log(s):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), s); print(s, flush=True); LOGL.append(s)


def fetch(url, dest, want=None):
    t0 = time.time(); err = ""
    for attempt in range(12):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if want and have == want:
            break
        if want and have > want:
            os.remove(dest); have = 0
        hdr = {"User-Agent": "curl/8.5.0"}
        if have and want:
            hdr["Range"] = "bytes=%d-" % have
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                if have and r.status != 206:
                    have = 0
                with open(dest, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 16 << 20)
            if want is None or os.path.getsize(dest) == want:
                break
        except Exception as ex:  # noqa: BLE001
            err = repr(ex)
            if "404" in err:
                break
        time.sleep(min(60, 5 * (attempt + 1)))
    got = os.path.getsize(dest) if os.path.exists(dest) else -1
    ok = (want is None and got > 0 and "404" not in err) or got == want
    log("fetch %s %s %d bytes %.0f s %s" % ("ok" if ok else "FAILED", os.path.basename(dest), got, time.time() - t0, err[-200:]))
    return ok


def prep(W):
    os.makedirs(os.path.join(W, "models"), exist_ok=True); os.makedirs(os.path.join(W, "bins"), exist_ok=True)
    import concurrent.futures as cf
    ex = cf.ThreadPoolExecutor(6); futs = []
    for fn, sz in (MODEL, MMPROJ):
        futs.append(ex.submit(fetch, HF + fn, os.path.join(W, "models", fn), sz))
    def getb(name, tag, kind, be):
        d = os.path.join(W, "bins", "%s-%s" % (name, be)); tgz = d + ".tar.gz"
        url = GU % (tag, tag, "rocm-gfx1151" if be == "rocm" else "vulkan") if kind == "u" else GG % (tag, tag, "rocm-10.0" if be == "rocm" else "vulkan")
        if not fetch(url, tgz):
            return False
        os.makedirs(d, exist_ok=True)
        with tarfile.open(tgz) as tf:
            tf.extractall(d)
        os.remove(tgz); return True
    bf = {(n, be): ex.submit(getb, n, t, k, be) for n, (t, k) in BUILDS.items() for be in ("rocm", "vk")}
    res = {"%s-%s" % k: f.result() for k, f in bf.items()}
    ok = all(f.result() for f in futs)
    json.dump(res, open(os.path.join(W, "bins.json"), "w"), indent=1)
    log("bins: %s; models ok=%s" % (res, ok))
    return ok


def sysfs(name):
    for p in glob.glob("/sys/class/drm/card*/device/" + name):
        try:
            return open(p).read().strip()
        except OSError:
            pass
    return ""


def vram():
    try:
        return int(sysfs("mem_info_vram_used") or 0), int(sysfs("mem_info_gtt_used") or 0)
    except ValueError:
        return 0, 0


def http(url, body=None, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def server_bin(W, arm):
    hits = glob.glob(os.path.join(W, "bins", arm, "**", "llama-server"), recursive=True)
    return hits[0] if hits else None


def launch(W, OUT, arm, rd, ntok):
    b = arm.replace("u29b", "u29")
    exe = server_bin(W, b)
    if not exe:
        return {"arm": arm, "round": rd, "err": "no binary"}
    dev = "ROCm0" if b.endswith("-rocm") else "Vulkan0"
    M = os.path.join(W, "models")
    args = [exe, "--model", os.path.join(M, MODEL[0]), "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0", "-c", "100000",
            "--device", dev, "-fa", "1", "-ngl", "999", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--parallel", "1",
            "--mmproj", os.path.join(M, MMPROJ[0]), "--no-mmproj-offload", "--image-min-tokens", "1024", "-lv", "4",
            "--host", "127.0.0.1", "--port", "18435"]
    env = dict(os.environ); env["LD_LIBRARY_PATH"] = os.path.dirname(exe) + ":" + env.get("LD_LIBRARY_PATH", "")
    if b.startswith("g") and b.endswith("-rocm"):
        # upstream's ROCm bundle links the system ROCm 7 runtime, which the runner lacks: lend it ours (TheRock) libs
        env["LD_LIBRARY_PATH"] = os.path.dirname(exe) + ":" + os.path.dirname(server_bin(W, "u29-rocm")) + ":" + env.get("LD_LIBRARY_PATH", "")
    logf = os.path.join(OUT, "srv_%s_r%d.log" % (arm, rd))
    row = {"arm": arm, "round": rd, "load": open("/proc/loadavg").read().split()[:3], "sclk_before": sysfs("pp_dpm_sclk").replace("\n", " ")}
    v0 = vram(); peak = list(v0)
    with open(logf, "w") as f:
        p = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT, cwd=os.path.dirname(exe), env=env)
        ok = False; t0 = time.time()
        while time.time() - t0 < 900:
            v = vram(); peak = [max(peak[0], v[0]), max(peak[1], v[1])]
            if p.poll() is not None:
                break
            try:
                if http("http://127.0.0.1:18435/health", timeout=5).get("status") == "ok":
                    ok = True; break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        row["load_s"] = round(time.time() - t0, 1); row["ok"] = ok
        if ok:
            msg = [{"role": "user", "content": "Write a detailed 800 word essay on the history of the printing press, with dates."}]
            for name, extra in (("greedy", {"temperature": 0, "top_k": 1}), ("t1", {"seed": 1})):
                try:
                    r = http("http://127.0.0.1:18435/v1/chat/completions", dict(messages=msg, max_tokens=ntok, chat_template_kwargs={"enable_thinking": False}, **extra))
                    t = r.get("timings", {})
                    row[name] = {"tg": t.get("predicted_per_second"), "n": t.get("predicted_n"), "pp": t.get("prompt_per_second"),
                                 "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
                                 "md5": __import__("hashlib").md5(r["choices"][0]["message"].get("content", "").encode()).hexdigest()[:12]}
                except Exception as ex:  # noqa: BLE001
                    row[name] = {"err": repr(ex)[-200:]}
                v = vram(); peak = [max(peak[0], v[0]), max(peak[1], v[1])]
            row["sclk_after"] = sysfs("pp_dpm_sclk").replace("\n", " ")
        try:
            p.terminate(); p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            p.kill(); p.wait()
    row["vram_base"], row["gtt_base"] = v0; row["vram_peak"], row["gtt_peak"] = peak
    return row


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--work", required=True)
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--ntok", type=int, default=256)
    ns = ap.parse_args(); W = ns.work; OUT = os.path.join(W, "out"); os.makedirs(OUT, exist_ok=True)
    if ns.cmd == "prep":
        ok = prep(W); open(os.path.join(OUT, "prep.txt"), "w").write("\n".join(LOGL) + "\n"); sys.exit(0 if ok else 1)
    have = json.load(open(os.path.join(W, "bins.json")))
    arms = []
    for be in os.environ.get("I21835_BACKENDS", "rocm,vk").split(","):
        for n in ("u29", "u29b", "g29", "u99", "u121", "g141"):
            if have.get("%s-%s" % (n.replace("u29b", "u29"), be)):
                arms.append("%s-%s" % (n, be))
    log("arms %s" % arms)
    # page cache pre-read
    subprocess.call("cat %s/models/*.gguf > /dev/null" % W, shell=True)
    for rd in range(ns.rounds):
        order = arms[rd % len(arms):] + arms[:rd % len(arms)]
        if rd % 2:
            order = order[::-1]
        for arm in order:
            row = launch(W, OUT, arm, rd, ns.ntok)
            log(json.dumps(row))
            with open(os.path.join(OUT, "rows.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
            time.sleep(10)
    open(os.path.join(OUT, "run.txt"), "w").write("\n".join(LOGL) + "\n")


if __name__ == "__main__":
    main()
