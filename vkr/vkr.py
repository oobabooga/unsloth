#!/usr/bin/env python3
"""vkr.py: gfx1151 Vulkan-vs-ROCm routing gaps, one runner, release b13171-mix-b01aa90 (HIP rocm-gfx1151 asset vs Vulkan asset).

1. llama-bench -ngl 99 -fa 1 -p 512,4096 -n 128 -d 0,16384 -r 3 per model, arms alternated HIP, VK, HIP_aa, VK_aa (pair 2 = A/A).
2. llama-perplexity wikitext-2 raw test, -c 2048 --chunks N -fa on -ngl 99: HIP writes --kl-divergence-base, VK and HIP_aa run
   --kl-divergence against it.
Stdlib only; no token is used or sent (HF / GitHub anonymous, sha256 checked).

  python -u vkr.py --work DIR --os linux|windows [--models q4q4,g26] [--kld q4q4,g26] [--chunks 40]
"""
import argparse, concurrent.futures as cf, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-b01aa90/"
ASSETS = {
    "linux": {"hip": (REL + "app-b13171-mix-b01aa90-linux-x64-rocm-gfx1151.tar.gz", "154b27051c365ef7e0c895ca521e528efff9d7ccbf47bd3d77d6678d4a8fcbaf"),
              "vk": (REL + "app-b13171-mix-b01aa90-linux-x64-vulkan.tar.gz", "a74193c2897bb6c4aedf3f27d9e22a93855ae87e5e76d2a8c635975e35b89730")},
    "windows": {"hip": (REL + "app-b13171-mix-b01aa90-windows-x64-rocm-gfx1151.zip", "4937cc367866f8de6599954d1bbd7a299e7a08d17a488f98d24e556dfbb7e42a"),
                "vk": (REL + "app-b13171-mix-b01aa90-windows-x64-vulkan.zip", "4758c0730d2786acf6bd9440cd984b8be16809990261fa94d839b6151322751d")}}
Q4 = "unsloth/Qwen4-35B-A3B-GGUF"; Q4R = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
G = "unsloth/gemma-4-26B-A4B-it-GGUF"; GR = "c099eb48e663fd284577b04978a94ffccb261841"
MODELS = {  # first file = -m
    "q4q4": [(Q4, Q4R, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
             (Q4, Q4R, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")],
    "g26": [(G, GR, "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c")]}
WIKI_SHA = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"
BENCH = ["-ngl", "99", "-fa", "1", "-p", "512,4096", "-n", "128", "-d", "0,16384", "-r", "3", "-o", "json"]
if os.environ.get("VKR_SMOKE"):  # local CPU plumbing check only
    BENCH = ["-ngl", "0", "-fa", "1", "-p", "16,32", "-n", "8", "-d", "0,64", "-r", "1", "-o", "json"]
ORDER = [("HIP", "hip"), ("VK", "vk"), ("HIP_aa", "hip"), ("VK_aa", "vk")]
ARM_ENV = {"VK_cs32": {"RADV_PERFTEST": "cswave32"}, "VK_cs32_aa": {"RADV_PERFTEST": "cswave32"}}
if os.environ.get("VKR_CS32"):  # follow-up: RADV compute wave32 arm (env only), alternated with plain VK and HIP
    ORDER = [("HIP", "hip"), ("VK", "vk"), ("VK_cs32", "vk"), ("HIP_aa", "hip"), ("VK_aa", "vk"), ("VK_cs32_aa", "vk")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = None
    for _ in range(8):
        try:
            h = hashlib.sha256(); n = 0; t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD %s got %s want %s" % (url, h.hexdigest(), sha); continue
            open(dest + ".ok", "w").close()
            return "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t0)
        except Exception as e:
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def unpack(arc, dest):
    os.makedirs(dest, exist_ok=True)
    if arc.endswith(".zip"):
        zipfile.ZipFile(arc).extractall(dest)
    else:
        t = tarfile.open(arc)
        t.extractall(dest, filter="tar") if hasattr(tarfile, "data_filter") else t.extractall(dest)
    return os.path.dirname(next(os.path.join(r, "llama-server" + EXE) for r, _, fs in os.walk(dest) if "llama-server" + EXE in fs))


def env_for(d, arm=None):
    e = dict(os.environ)
    e.pop("RADV_PERFTEST", None)
    e.update(ARM_ENV.get(arm, {}))
    k = "PATH" if WIN else "LD_LIBRARY_PATH"
    e[k] = os.pathsep.join([d, e.get(k, "")])
    return e


def run(argv, logf, env, timeout):
    t0 = time.time()
    with open(logf, "w", encoding="utf-8") as lf:
        lf.write("$ %s\n" % " ".join(argv)); lf.flush()
        try:
            r = subprocess.run(argv, stdout=subprocess.PIPE, stderr=lf, env=env, timeout=timeout)
            out, rc = r.stdout.decode("utf-8", "replace"), r.returncode
        except subprocess.TimeoutExpired as e:
            out, rc = (e.stdout or b"").decode("utf-8", "replace"), "timeout"
    with open(logf, "a", encoding="utf-8") as lf:
        lf.write("\n---- stdout\n" + out)
    log("ran", os.path.basename(logf), "rc", rc, "in %.0f s" % (time.time() - t0))
    return rc, out


def grep(path, *keys):
    try:
        return [l.rstrip() for l in open(path, encoding="utf-8", errors="replace") if l.lstrip().startswith(keys)
                or any(k in l for k in ("Final estimate", "model buffer size"))]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--os", required=True, choices=["linux", "windows"])
    ap.add_argument("--models", default="q4q4,g26"); ap.add_argument("--kld", default="q4q4,g26")
    ap.add_argument("--chunks", type=int, default=40); ap.add_argument("--skip-bench", action="store_true")
    a = ap.parse_args()
    W = a.work; O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    models = [m for m in a.models.split(",") if m]; kmods = [m for m in a.kld.split(",") if m]
    res = {"os": a.os, "release": "b13171-mix-b01aa90", "bench_args": BENCH, "order": [x[0] for x in ORDER], "notes": [], "bench": {}, "kld": {}}
    sp = lambda: json.dump(res, open(os.path.join(O, "result.json"), "w", encoding="utf-8"), indent=1)  # noqa: E731
    raw = open(os.path.join(HERE, "wiki.test.raw"), "rb").read().replace(b"\r\n", b"\n")  # a Windows checkout may add CRLF
    wiki = os.path.join(W, "wiki.test.raw"); open(wiki, "wb").write(raw)
    ws = hashlib.sha256(raw).hexdigest(); res["wiki_sha256"] = ws
    if ws != WIKI_SHA:
        res["notes"].append("wiki.test.raw sha mismatch %s" % ws); kmods = []
    # ---- downloads (parallel)
    t0 = time.time()
    jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in ASSETS[a.os].values()]
    for m in sorted(set(models) | set(kmods)):
        for repo, rev, path, sha in MODELS[m]:
            jobs.append(("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, path), os.path.join(W, "m", m, os.path.basename(path)), sha))
    with cf.ThreadPoolExecutor(len(jobs)) as ex:
        for f in [ex.submit(fetch, *j) for j in jobs]:
            log(f.result())
    log("downloads done in %.0f s" % (time.time() - t0))
    # ---- bins
    bins = {}
    for k, (u, s) in ASSETS[a.os].items():
        bins[k] = unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k))
        have = {t: os.path.exists(os.path.join(bins[k], t + EXE)) for t in ("llama-bench", "llama-perplexity", "llama-server")}
        res.setdefault("tools", {})[k] = have
        r = subprocess.run([os.path.join(bins[k], "llama-server" + EXE), "--list-devices"], capture_output=True, text=True,
                           env=env_for(bins[k]), timeout=300, encoding="utf-8", errors="replace")
        v = subprocess.run([os.path.join(bins[k], "llama-server" + EXE), "--version"], capture_output=True, text=True,
                           env=env_for(bins[k]), timeout=300, encoding="utf-8", errors="replace")
        txt = r.stdout + r.stderr + "\n" + v.stdout + v.stderr
        open(os.path.join(O, "devices_%s.txt" % k), "w", encoding="utf-8").write(txt)
        res.setdefault("devices", {})[k] = [l.strip() for l in txt.splitlines() if re.match(r"\s*(ROCm|HIP|Vulkan)\d+:", l) or l.startswith("version")]
        log(k, have, res["devices"][k])
        want = "Vulkan0" if k == "vk" else ("ROCm0", "HIP0")
        if not any(w in txt for w in ((want,) if isinstance(want, str) else want)):
            res["notes"].append("%s lists no GPU device (VOID for this arm)" % k)
    if not WIN:
        for c in (["sh", "-c", "vulkaninfo --summary 2>&1 | head -60"],
                  ["sh", "-c", "vulkaninfo 2>/dev/null | grep -iE 'subgroupSize|deviceName|driverInfo' | head -8; echo '-- RADV_PERFTEST=cswave32:'; "
                   "RADV_PERFTEST=cswave32 vulkaninfo 2>/dev/null | grep -iE 'subgroupSize|deviceName|driverInfo' | head -8"], ["dpkg-query", "-W", "-f", "${Package} ${Version}\\n", "mesa-vulkan-drivers", "libvulkan1"]):
            try:
                rr = subprocess.run(c, capture_output=True, text=True, timeout=120)
                open(os.path.join(O, "vk_driver.txt"), "a", encoding="utf-8").write("$ %s\n%s%s\n" % (c, rr.stdout, rr.stderr))
            except Exception as e:
                open(os.path.join(O, "vk_driver.txt"), "a", encoding="utf-8").write("$ %s: %s\n" % (c, e))
    sp()
    # ---- per model: bench (4 alternated arms), then KLD
    for m in models + [x for x in kmods if x not in models]:
        mp = os.path.join(W, "m", m, os.path.basename(MODELS[m][0][2]))
        if m in models and not a.skip_bench:
            res["bench"][m] = {}
            for arm, b in ORDER:
                exe = os.path.join(bins[b], "llama-bench" + EXE)
                if not os.path.exists(exe):
                    res["bench"][m][arm] = "llama-bench missing in %s bundle" % b; continue
                rc, out = run([exe, "-m", mp] + BENCH, os.path.join(O, "bench_%s_%s.log" % (m, arm)), env_for(bins[b], arm), 5400)
                open(os.path.join(O, "bench_%s_%s.json" % (m, arm)), "w", encoding="utf-8").write(out)
                try:
                    rows = json.loads(out)
                    res["bench"][m][arm] = [{"n_prompt": r["n_prompt"], "n_gen": r["n_gen"], "n_depth": r.get("n_depth"), "avg_ts": r["avg_ts"],
                                             "stddev_ts": r["stddev_ts"], "samples_ts": r.get("samples_ts"), "backends": r.get("backends"),
                                             "gpu_info": r.get("gpu_info"), "build_commit": r.get("build_commit")} for r in rows]
                except Exception as e:
                    res["bench"][m][arm] = "rc %s, json parse failed: %s" % (rc, e)
                log(m, arm, json.dumps(res["bench"][m][arm])[:1500]); sp()
        if m in kmods:
            pp = {b: os.path.join(bins[b], "llama-perplexity" + EXE) for b in bins}
            if not all(os.path.exists(p) for p in pp.values()):
                res["kld"][m] = "llama-perplexity missing: %s" % {b: os.path.exists(p) for b, p in pp.items()}; sp(); continue
            kb = os.path.join(W, "kld_%s.bin" % m)
            common = ["-m", mp, "-f", wiki, "-c", "128" if os.environ.get("VKR_SMOKE") else "2048", "--chunks", str(a.chunks), "-fa", "on", "-ngl", "99"]
            r = {}
            rc, _ = run([pp["hip"]] + common + ["--kl-divergence-base", kb], os.path.join(O, "kld_%s_HIP_base.log" % m), env_for(bins["hip"]), 5400)
            r["HIP_base"] = {"rc": rc, "lines": grep(os.path.join(O, "kld_%s_HIP_base.log" % m), "Final estimate", "load_tensors:")}
            for arm, b in (("VK", "vk"), ("HIP_aa", "hip")):
                lf = os.path.join(O, "kld_%s_%s.log" % (m, arm))
                rc, _ = run([pp[b]] + common + ["--kl-divergence-base", kb, "--kl-divergence"], lf, env_for(bins[b]), 5400)
                r[arm] = {"rc": rc, "lines": grep(lf, "Mean PPL", "Mean    KLD", "Maximum KLD", "99.9%   KLD", "99.0%   KLD", "Median  KLD",
                                                  "Same top p", "Mean ln(PPL", "RMS", "load_tensors:")}
            res["kld"][m] = r; log("kld", m, json.dumps(r)[:3000]); sp()
            try:
                os.remove(kb)
            except Exception:
                pass
    res["done"] = True; sp(); log("done")


if __name__ == "__main__":
    main()
