#!/usr/bin/env python3
"""d1md.py --work W --models inkling,qwen4,nemochonk: base vs head Studio Auto plan on Windows 11 gfx1151, then real launches.
base = unsloth main (depth-1 clone); head = the same tree + the patches in this folder (*.patch, applied in name order):
the Windows HIP APU shared-memory cap and the Inkling 2 Vulkan chunk-copy price. Per model: plan-only captures (studio_argv_real.py)
for base/head x HIP/Vulkan r14.2 bundles on THIS host, then launches with one short completion + a 4k prompt: head HIP, head Vulkan
(only where head differs from base) and base HIP for inkling (the known failure, same-job control). WDDM counters + DXGI sampled.
Public inputs only; no token.
"""
import argparse, concurrent.futures as cf, glob, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import i24596 as I  # noqa: E402
import m24612 as M  # noqa: E402
import d1m as D  # noqa: E402
import d1mc as C  # noqa: E402

log = I.log


def registry_dump(O):
    out = {}
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\DirectX") as k:
            for i in range(winreg.QueryInfoKey(k)[0]):
                sk = winreg.EnumKey(k, i)
                if not sk.startswith("{"):
                    continue
                with winreg.OpenKey(k, sk) as a:
                    rec = {}
                    for v in ("Description", "VendorId", "DedicatedVideoMemory", "DedicatedSystemMemory", "SharedSystemMemory", "AdapterFamily"):
                        try:
                            rec[v] = winreg.QueryValueEx(a, v)[0]
                        except OSError:
                            pass
                    out[sk] = rec
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    json.dump(out, open(os.path.join(O, "dx_registry.json"), "w"), indent=1, default=str)
    log("registry", json.dumps(out, default=str)[:1500])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="inkling,qwen4,nemochonk")
    ap.add_argument("--budget-min", type=float, default=150)
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    T0 = time.time(); keys = a.models.split(",")
    dl = cf.ThreadPoolExecutor(1); pend = {keys[0]: dl.submit(M.get_model, W, keys[0])}
    with cf.ThreadPoolExecutor(4) as ex:
        futs = [ex.submit(M.fetch_ro, I.ASSETS[k][0], os.path.join(W, "dl", os.path.basename(I.ASSETS[k][0])), I.ASSETS[k][1]) for k in I.ASSETS]
        cap = ex.submit(I.capture_python, W, O)
        src = os.path.join(W, "unsloth")
        cl = ex.submit(subprocess.run, ["git", "-c", "core.autocrlf=false", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], timeout=1800)
        for f in futs:
            log(f.result())
        cap_py, cap_gpu = cap.result(); cl.result()
    head = os.path.join(W, "unsloth_head")
    subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "-q", src, head], timeout=600)
    status = {"tag": I.TAG, "models": keys, "notes": [], "base_commit": subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %s"], capture_output=True, text=True).stdout.strip()}
    for p in sorted(glob.glob(os.path.join(HERE, "*.patch"))):
        r = subprocess.run(["git", "-C", head, "apply", "--whitespace=nowarn", p], capture_output=True, text=True)
        status["notes"].append("apply %s rc %d %s" % (os.path.basename(p), r.returncode, (r.stdout + r.stderr)[-400:]))
        log(status["notes"][-1])
        if r.returncode != 0:  # head == base would be a void comparison
            json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
            raise SystemExit("patch %s does not apply" % os.path.basename(p))
    bins = {k: I.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k)) for k, (u, _s) in I.ASSETS.items()}
    for k in bins:
        I.probe(k, bins[k], O)
    registry_dump(O)
    dx = None
    try:
        dx = C.Dxgi(); log("DXGI", json.dumps(dx.desc), json.dumps(dx.q()))
    except Exception as e:  # noqa: BLE001
        log("DXGI failed", e)
    R = {b: D.Runner(W, O, bins[b]) for b in bins}
    os.makedirs(os.path.join(O, "samp"), exist_ok=True)
    allcaps = {}
    for i, key in enumerate(keys):
        if (time.time() - T0) / 60 > a.budget_min:
            status["notes"].append("budget hit before %s" % key); break
        try:
            md = pend.pop(key).result(timeout=max(60, a.budget_min * 60 - (time.time() - T0)))
        except Exception as e:  # noqa: BLE001  (a stalled download must not eat the job)
            status["notes"].append("%s download not done: %s" % (key, type(e).__name__)); log(status["notes"][-1]); break
        if i + 1 < len(keys):
            pend[keys[i + 1]] = dl.submit(M.get_model, W, keys[i + 1])
        main_f = os.path.join(md, D.ARGV[key][0])
        caps = {}
        for tree, tdir in (("base", src), ("head", head)):
            for b in ("hip", "vk"):
                t = "%s_%s" % (tree, b)
                j = os.path.join(O, "sargv", key, "%s.json" % t); os.makedirs(os.path.dirname(j), exist_ok=True)
                e = I.env_for(bins[b]); e["PYTHONDONTWRITEBYTECODE"] = "1"
                r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(tdir, "studio", "backend"),
                                    "--fakebin", os.path.join(bins[b], I.SERVER), "--model", main_f, "--ctx", "0", "--spec", "auto",
                                    "--label", "%s_%s" % (t, key), "--out-json", j], capture_output=True, text=True, env=e, timeout=900,
                                   encoding="utf-8", errors="replace")
                open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
                if r.returncode == 0 and os.path.exists(j):
                    rj = json.load(open(j, encoding="utf-8"))
                    if rj.get("argv"):
                        caps[t] = I.clean(rj["argv"])
                v = caps.get(t) or []
                g = lambda f: v[v.index(f) + 1] if f in v else None  # noqa: E731
                log("capture", key, t, "rc", r.returncode, "-c", g("-c"), "-ub", g("--ubatch-size"), "np", g("--parallel"),
                    [ln for ln in (r.stdout + r.stderr).splitlines() if "Windows keeps at most" in ln or "GPUs free" in ln][-2:])
        allcaps[key] = caps
        json.dump(allcaps, open(os.path.join(O, "STUDIO.json"), "w", encoding="utf-8"), indent=1)

        def run(name, b, argv):
            R[b].main = {key: main_f}
            s = C.Sampler(dx, os.path.join(O, "samp", "%s_%s.jsonl" % (key, name)))
            try:
                return R[b].launch(key, name, argv)
            finally:
                s.close()

        if "head_hip" in caps:
            run("head_hip", "hip", caps["head_hip"])
        if key == "inkling" and "base_hip" in caps:
            run("base_hip", "hip", caps["base_hip"])
        if "head_vk" in caps and caps.get("head_vk") != caps.get("base_vk"):
            run("head_vk", "vk", caps["head_vk"])
        if i + 1 < len(keys):
            for f in os.listdir(md):
                try:
                    os.remove(os.path.join(md, f))
                except OSError:
                    pass
    status["total_min"] = round((time.time() - T0) / 60, 1)
    json.dump(status, open(os.path.join(O, "status.json"), "w", encoding="utf-8"), indent=1)
    log("done", json.dumps(status))
    sys.stdout.flush(); os._exit(0)  # a stuck download thread must not hold the job


if __name__ == "__main__":
    main()
