#!/usr/bin/env python3
"""m24612.py (kit_win, Windows 11 copy): Studio Auto ROCm/HIP vs Vulkan per model on one AMD CI gfx1151 (Strix Halo) Windows runner,
after unslothai/unsloth#24612. Same as the Linux kit except: Windows x64 bundles (.zip, llama-server.exe), PATH for the bundle DLLs,
capture venv = Studio's Windows ROCm torch (install.ps1: AMD multi-arch index, torch[device-gfx1151]==2.11.0+rocm7.14.0), Windows
driver / adapter diagnostics.

For each model (public HF GGUF at a pinned revision, sha256 = LFS, the drafter / projector Studio's own pickers choose from the
repo listing): Studio's real Auto argv captured plan-only on THIS host from unsloth main against each r14.2 bundle
(b13171-mix-036ab38 ROCm gfx1151 and Vulkan), then h8bench rounds (arms rotated, fresh server per launch, temperature 0, thinking
off): U_hip (ROCm, the new default), U_vk (Vulkan), and U_hip_aa (A/A repeat of U_hip) on the --aa model. Scenarios pp8k, pp32k,
d0, d16k, chat. The next model downloads while the current one is benched; each model is deleted after its cells.
Reuses i24596.py (bundle fetch / unpack / probe, capture venv with ROCm torch, argv cleaning).
"""
import argparse, concurrent.futures as cf, hashlib, json, os, shutil, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import i24596 as I  # noqa: E402

I.DRY = None
HF = "https://huggingface.co/%s/resolve/%s/%s"
# key: (repo, revision, [(repo path, sha256, bytes)], main shard basename). Drafter / mmproj = Studio's _pick_mtp / _pick_dspark /
# _pick_dflash_sidecar on the repo listing (unsloth main 668f285b), files flattened into one folder (root layout).
MODELS = {
    "qwen4": ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad", [
        ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6", 24719106144),
        ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240),
        ("mmproj-F16.gguf", "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6", 899283200)]),  # anchor: same files as #24596 runs (embedded MTP)
    "gemma26": ("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", [
        ("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c", 17.01e9),
        ("mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b", 0.46e9),
        ("mmproj-F16.gguf", "418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f", 1.19e9)]),
    "inkling": ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", [
        ("Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17.63e9),
        ("dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0", 0.50e9),
        ("mmproj-F16.gguf", "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f", 0.64e9)]),
    "qwen38_27b": ("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", [
        ("Qwen3.8-27B-UD-Q4_K_XL.gguf", "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211", 17.66e9),
        ("MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e", 1.37e9),
        ("mmproj-F16.gguf", "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e", 0.93e9)]),
    "qwen35_9b": ("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5", [
        ("Qwen3.5-9B-UD-Q4_K_XL.gguf", "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293", 5.97e9),
        ("mmproj-F16.gguf", "f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f", 0.92e9)]),
    "nemochonk": ("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "230bd63684ec5070de38c6feecec8ce2767de429", [
        ("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", "acaa1922b5c5ec587179a7781ae1d144a985b7929406e9a21c4d59dc0a594c8d", 49.52e9),
        ("UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", "c874ab8b2eac25887ac94889ef1bf966f91945e35f107f020d1f1b84b94ff5c4", 3.86e9),
        ("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce", 3.53e9),
        ("mmproj-F16.gguf", "35d858593cc3a0e5a235e830a02a1aa01956e7f9ffc515475902eef2ae8776c0", 3.34e9)]),
    "muse30b": ("unsloth/Muse-Glimmer-1.5-30B-GGUF", "ed6648bec6218743a833b54606b4ab8a6fce0d87", [
        ("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa", 15.69e9),
        ("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9", 1.88e9),
        ("mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "117d56155de6e58119cc05d29ec1a7a9870c27430ec519648c3323bd3179a629", 1.66e9)]),
    "gemma12": ("unsloth/gemma-4-12b-it-GGUF", "fc034cfff751157913579611efad8462ac1be606", [
        ("gemma-4-12b-it-UD-Q4_K_XL.gguf", "90fd944d227e9d9b68e7e2c7d5b57b79d4c66ed521b0919fbbd932cf834f6f8e", 7.37e9),
        ("mtp-gemma-4-12b-it.gguf", "145db9094bc0f85f1701e255a2ed216dcc9800fc8bc8631ad00905b456bd451b", 0.47e9),
        ("mmproj-F16.gguf", "91f086971e56d7a7d8d39e271873fccdb49541bd259d6e02c401a4f1cb7a219e", 0.18e9)]),
}
log = I.log


def fetch_ro(url, dest, sha):
    """i24596.fetch without writing the per-machine cache (reads it): this job pulls ~190 GB and must not fill the runner."""
    if os.path.exists(dest + ".ok"):
        return "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    croot = os.environ.get("AMD_CI_CACHE_ROOT")
    cf_ = os.path.join(croot, "f3models", sha[:16] + "_" + os.path.basename(dest)) if croot else None
    if cf_ and os.path.exists(cf_ + ".ok"):
        try:
            try:
                os.link(cf_, dest)
            except OSError:
                shutil.copyfile(cf_, dest)
            open(dest + ".ok", "w").close()
            return "CACHE_HIT %s %s" % (os.path.basename(dest), sha[:12])
        except Exception as e:  # noqa: BLE001
            log("cache read failed", cf_, e)
    last = None
    for _ in range(8):
        try:
            h = hashlib.sha256(); n = 0; t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD %s got %s" % (url, h.hexdigest()); continue
            open(dest + ".ok", "w").close()
            return "SHA_OK %s %s (%.2f GB in %.0f s)" % (os.path.basename(dest), sha[:12], n / 1e9, time.time() - t0)
        except Exception as e:  # noqa: BLE001
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    raise RuntimeError("DL_FAIL %s %s" % (url, last))


def disk(W):
    u = shutil.disk_usage(W); return "free %.1f GB of %.1f GB" % (u.free / 1e9, u.total / 1e9)


def get_model(W, key):
    repo, rev, files = MODELS[key]
    md = os.path.join(W, "m", key)
    tw = time.time()
    while shutil.disk_usage(W).free < sum(f[2] for f in files) + 25e9:  # wait for the previous model's deletion
        if time.time() - tw > 5400:
            raise RuntimeError("no disk for %s: %s" % (key, disk(W)))
        time.sleep(20)
    log("download", key, disk(W))
    with cf.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda f: fetch_ro(HF % (repo, rev, f[0]), os.path.join(md, os.path.basename(f[0])), f[1]), files))
    for r in res:
        log(key, r)
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", required=True, help="comma list of keys, run in order; key:R sets R rounds")
    ap.add_argument("--aa", default="", help="model key that also gets the U_hip_aa arm")
    ap.add_argument("--budget-min", type=float, default=70, help="past this, remaining models drop to 2 rounds")
    ap.add_argument("--cap-ctx", type=int, default=0, help="when Studio's -c exceeds this (either bundle), also run U_hip_c / U_vk_c "
                    "(+ U_hip_c_aa on --aa): Studio's argv with only -c set to this value (run 1 on Windows: HIP 'unspecified launch "
                    "failure' at -c 1048576 on qwen4 / inkling / nemochonk, Vulkan compute-buffer OOM on inkling)")
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    order = [(m.split(":")[0], int(m.split(":")[1]) if ":" in m else 3) for m in a.models.split(",")]
    status = {"tag": I.TAG, "models": order, "aa": a.aa, "notes": [], "disk_start": disk(W)}
    T0 = time.time()
    log("start", disk(W))
    dl = cf.ThreadPoolExecutor(1)  # one model ahead
    pending = {order[0][0]: dl.submit(get_model, W, order[0][0])}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(fetch_ro, I.ASSETS[k][0], os.path.join(W, "dl", os.path.basename(I.ASSETS[k][0])), I.ASSETS[k][1]) for k in I.ASSETS]
        cap = ex.submit(I.capture_python, W, O)
        src = os.path.join(W, "unsloth")
        cl = ex.submit(subprocess.run, ["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], timeout=1800)
        for f in futs:
            log(f.result())
        cap_py, cap_gpu = cap.result(); cl.result()
    bins = {k: I.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k)) for k, (u, _s) in I.ASSETS.items()}
    for k in list(bins):
        out = I.probe(k, bins[k], O)
        if not any(t in out for t in (("Vulkan0",) if k == "vk" else ("ROCm0", "HIP0"))):
            status["notes"].append("%s lists no GPU device" % k); log("WARNING", status["notes"][-1])
    dv = ""
    for c in ((["vulkaninfo", "--summary"], ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object Name, "
              "DriverVersion, DriverDate, AdapterRAM, PNPDeviceID | Format-List; Get-CimInstance Win32_ComputerSystem | Select-Object "
              "TotalPhysicalMemory | Format-List; Get-PSDrive -PSProvider FileSystem | Format-Table -AutoSize | Out-String -Width 200"])
              if I.WIN else (["vulkaninfo", "--summary"], ["dpkg-query", "-W", "-f", "${Package} ${Version}\\n", "mesa-vulkan-drivers", "libvulkan1"])):
        try:
            r = subprocess.run(c, capture_output=True, text=True, timeout=120); dv += "$ %s (rc %s)\n%s%s\n" % (" ".join(c), r.returncode, r.stdout[-5000:], r.stderr[-800:])
        except Exception as e:  # noqa: BLE001
            dv += "$ %s: %s\n" % (" ".join(c), e)
    open(os.path.join(O, "vk_driver.txt"), "w", encoding="utf-8").write(dv)
    status["studio_commit"] = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
    status["torch_gpu"] = cap_gpu; log("studio", status["studio_commit"], "torch_gpu", cap_gpu)
    pb = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "backend_probe.py"), os.path.join(src, "studio")], capture_output=True,
                        text=True, timeout=900, encoding="utf-8", errors="replace")
    open(os.path.join(O, "studio_backend_probe.txt"), "w", encoding="utf-8").write(pb.stdout + pb.stderr)
    log("studio backend probe rc", pb.returncode, (pb.stdout + pb.stderr)[-2500:])
    log("setup done in %.0f s" % (time.time() - T0))
    allcaps = {}
    for i, (key, rounds) in enumerate(order):
        try:
            md = pending.pop(key).result()
        except Exception as e:  # noqa: BLE001
            status["notes"].append("%s download failed: %s" % (key, e)); log("FETCH FAILED", key, e)
            if i + 1 < len(order):
                pending[order[i + 1][0]] = dl.submit(get_model, W, order[i + 1][0])
            continue
        if i + 1 < len(order):
            pending[order[i + 1][0]] = dl.submit(get_model, W, order[i + 1][0])
        el = (time.time() - T0) / 60
        if el > a.budget_min * 0.6 and rounds > 2:
            status["notes"].append("%s: %.0f min elapsed, rounds %d -> 2" % (key, el, rounds)); rounds = 2
        files = [os.path.join(md, os.path.basename(f[0])) for f in MODELS[key][2]]
        main_f = files[0]
        caps = {}
        for t, b in (("stvk", "vk"), ("sthip", "hip")):
            j = os.path.join(O, "sargv", key, "%s.json" % t); os.makedirs(os.path.dirname(j), exist_ok=True)
            e = I.env_for(bins[b]); e["PYTHONDONTWRITEBYTECODE"] = "1"
            r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                "--fakebin", os.path.join(bins[b], I.SERVER), "--model", main_f, "--ctx", "0", "--spec", "auto",
                                "--label", "%s_%s" % (t, key), "--out-json", j], capture_output=True, text=True, env=e, timeout=900,
                               encoding="utf-8", errors="replace")
            open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
            pl = [x for x in (r.stdout + r.stderr).splitlines() if x.startswith("[plan]")]
            log("capture", key, t, "rc", r.returncode, pl[-1][:3000] if pl else (r.stdout + r.stderr)[-2500:])
            if r.returncode == 0 and os.path.exists(j):
                rj = json.load(open(j, encoding="utf-8"))
                if rj.get("argv"):
                    caps[t] = {"argv": I.clean(rj["argv"]), "env": rj.get("env_added") or {}}
        for t, c in caps.items():  # pp32k needs >= 40960 tokens per slot; raise -c only when Studio's own pick is below that
            v = c["argv"]
            if "-c" in v:
                n = int(v[v.index("-c") + 1]); np_ = int(v[v.index("--parallel") + 1]) if "--parallel" in v else 1
                per = n if "--kv-unified" in v else n // max(1, np_)
                if per < 40960:
                    v[v.index("-c") + 1] = str(40960 * (1 if "--kv-unified" in v else max(1, np_)))
                    status["notes"].append("%s %s: -c %d (per slot %d) raised to %s for pp32k" % (key, t, n, per, v[v.index("-c") + 1]))
        allcaps[key] = caps
        json.dump(allcaps, open(os.path.join(O, "STUDIO.json"), "w", encoding="utf-8"), indent=1)
        arms = []
        for name, b, cp in (("U_hip", "hip", "sthip"), ("U_vk", "vk", "stvk"), ("U_hip_aa", "hip", "sthip")):
            if name == "U_hip_aa" and key != a.aa:
                continue
            if cp not in caps:
                status["notes"].append("%s %s skipped: capture %s missing" % (key, name, cp)); continue
            env = {I.LIBVAR: os.pathsep.join([bins[b], os.environ.get(I.LIBVAR, "")])}
            env.update({k: v for k, v in caps[cp]["env"].items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_", "RADV_", "MESA_"))})
            if I.WIN and caps[cp]["env"].get("PATH"):  # Studio's own Windows launch PATH (bundle dir first, then torch\lib)
                env["PATH"] = caps[cp]["env"]["PATH"]
            arms.append({"name": name, "cmd": [os.path.join(bins[b], I.SERVER), "-m", main_f, "--host", "127.0.0.1", "--port", str(I.PORT)] + caps[cp]["argv"],
                         "port": I.PORT, "ready_s": 1500, "extra_body": I.EX, "env": env, "files": [f for f in files if os.path.exists(f)]})
        over = a.cap_ctx and any("-c" in c["argv"] and int(c["argv"][c["argv"].index("-c") + 1]) > a.cap_ctx for c in caps.values())
        if over:
            status["notes"].append("%s: Studio -c over %d, capped arms U_hip_c / U_vk_c added" % (key, a.cap_ctx))
            for src_name, nm in (("U_hip", "U_hip_c"), ("U_vk", "U_vk_c"), ("U_hip_aa", "U_hip_c_aa")):
                x0 = next((x for x in arms if x["name"] == src_name), None)
                if x0 is None:
                    continue
                cmd = list(x0["cmd"])
                if "-c" in cmd:
                    cmd[cmd.index("-c") + 1] = str(a.cap_ctx)
                arms.append(dict(x0, name=nm, cmd=cmd))
        for x in arms:
            log("arm", key, x["name"], " ".join(x["cmd"]), "env", json.dumps({k: v for k, v in x["env"].items() if k != I.LIBVAR}))
        if len(arms) >= 2:
            plan = {"prompts": os.path.join(HERE, "prompts.json"), "rounds": rounds, "groups": [{"name": key, "arms": arms}],
                    "scens": ["pp8k", "pp32k", "d0", "d16k", "chat"], "mem": "none" if I.WIN else "amdgpu", "idle_mib": 10 ** 9}
            pp = os.path.join(O, "plan_%s.json" % key); json.dump(plan, open(pp, "w", encoding="utf-8"), indent=1)
            e = dict(os.environ); e["QB_NDEC"] = "256"; e["QB_CHAT_N"] = "256"
            tb = time.time()
            rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")], env=e)
            log("h8bench", key, "rc", rc, "%.0f s" % (time.time() - tb))
            d = os.path.join(O, "bench", key)
            if os.path.exists(os.path.join(d, "rows.jsonl")):
                r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "summ.py"), d, "U_vk"], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace")
                open(os.path.join(O, "summ_%s.md" % key), "w", encoding="utf-8").write(r.stdout + r.stderr); log("\n" + key + "\n" + r.stdout + r.stderr[-2000:])
        else:
            status["notes"].append("%s: fewer than 2 arms, not benched" % key)
        shutil.rmtree(md, ignore_errors=True)
        log("deleted", key, disk(W), "elapsed %.1f min" % ((time.time() - T0) / 60))
        json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    status["disk_end"] = disk(W); status["total_min"] = round((time.time() - T0) / 60, 1)
    json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    log("status", json.dumps(status)[:3000])
    print("=== M24612 DONE ===", flush=True)


if __name__ == "__main__":
    main()
