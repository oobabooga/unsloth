"""One MiniMax-H3 process: the pre-download gate, the load, N clips; host and GPU memory sampled all along. Observes only."""
import argparse, hashlib, json, os, subprocess, sys, threading, time, traceback
from pathlib import Path

GB = 1e9
ap = argparse.ArgumentParser()
for n in ("root", "out"):
    ap.add_argument("--" + n, required=True)
ap.add_argument("--clips", type=int, default=1)
ap.add_argument("--steps", type=int, default=3)
a = ap.parse_args()
root = str(Path(a.root).resolve())
sys.path.insert(0, root)
import psutil

me = psutil.Process()
rows, phase, stop = [], ["start"], threading.Event()


def status():
    out = {}
    if os.name == "nt":
        m = me.memory_info()
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in ("tp", "ap", "tpf", "apf", "tv", "av", "ae")]
        x = MS(); x.n = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(x))
        t = sys.modules.get("torch"); r = 0.0
        try:
            if t is not None and t.cuda.is_initialized():
                r = t.cuda.memory_reserved() / GB
        except Exception:  # noqa: BLE001
            pass
        return {"private": m.private / GB, "wset": m.wset / GB, "commit": (x.tpf - x.apf) / GB, "commit_limit": x.tpf / GB, "torch": r, "private_less_torch": m.private / GB - r, "phys_less_torch": (x.tp - x.ap) / GB - r}
    for line in open("/proc/self/status"):
        k, _, v = line.partition(":")
        if k in ("RssAnon", "RssFile", "RssShmem", "VmHWM", "VmSwap"):
            out[k] = int(v.split()[0]) * 1024 / GB
    return out


def cgroup():
    try:
        rel = open("/proc/self/cgroup").read().strip().split("::")[-1]
        d = Path("/sys/fs/cgroup" + rel)
        return {k: (d / f"memory.{k}").read_text().strip() for k in ("current", "max", "peak") if (d / f"memory.{k}").exists()}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


gpu_counter = {"shared": 0.0, "dedicated": 0.0}


def win_gpu():
    q = (f"while($true){{$c=(Get-Counter '\\GPU Process Memory(pid_{os.getpid()}_*)\\Shared Usage','\\GPU Process Memory(pid_{os.getpid()}_*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples;"
         "$s=0;$d=0;foreach($x in $c){if($x.Path -like '*shared usage'){$s+=$x.CookedValue}else{$d+=$x.CookedValue}};Write-Output \"$s $d\";Start-Sleep -Milliseconds 300}")
    p = subprocess.Popen(["powershell", "-NoProfile", "-Command", q], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    for line in p.stdout:
        if stop.is_set():
            break
        try:
            s, d = line.split()
            gpu_counter.update(shared=float(s) / GB, dedicated=float(d) / GB)
        except ValueError:
            pass
    p.kill()


def sample():
    while not stop.is_set():
        vm = psutil.virtual_memory()
        rows.append(dict(t=time.time(), phase=phase[0], avail=vm.available / GB, swap=psutil.swap_memory().used / GB, **status(),
                         **({"gpu_shared": gpu_counter["shared"], "gpu_dedicated": gpu_counter["dedicated"]} if os.name == "nt" else {})))
        stop.wait(0.2)


threading.Thread(target=sample, daemon=True).start()
if os.name == "nt":
    threading.Thread(target=win_gpu, daemon=True).start()
res = {"verdict": "error", "clips": [], "log": [], "cgroup_start": cgroup()}


def peaks(name):
    r = [x for x in rows if x["phase"] == name]
    if not r:
        return {}
    out = {k + "_max": round(max(x.get(k, 0) for x in r), 2) for k in r[0] if k not in ("t", "phase", "avail")}
    out["avail_min"] = round(min(x["avail"] for x in r), 2)
    if os.name == "nt":
        out["private_less_gpu_max"] = round(max(x["private"] - x["gpu_shared"] - x["gpu_dedicated"] for x in r), 2)
        out["private_less_shared_max"] = round(max(x["private"] - x["gpu_shared"] for x in r), 2)
    return out


try:
    import torch

    res["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
    c0 = cgroup()
    x = torch.ones(2 << 30, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    res["gtt_charge_check"] = {"before": c0.get("current"), "after_2gib_on_gpu": cgroup().get("current")}
    del x
    torch.cuda.empty_cache()
    from core.inference import video as V

    assert str(Path(V.__file__).resolve()).startswith(root), V.__file__
    from core.inference.diffusion_memory import _safe_device_budget_mib, settled_snapshot_device_memory
    from core.inference.diffusion_device import resolve_diffusion_device_target

    mem = settled_snapshot_device_memory(resolve_diffusion_device_target())
    res["memory"] = {"kind": mem.memory_kind, "free_mib": mem.free_mib, "total_mib": mem.total_mib, "usable_mib": _safe_device_budget_mib(mem),
                     "os_total_gb": round(psutil.virtual_memory().total / GB, 1), "os_available_gb": round(psutil.virtual_memory().available / GB, 1)}
    print("MEMORY", json.dumps(res["memory"]), flush=True)
    REPO = "MiniMaxAI/MiniMax-H3"
    phase[0] = "gate"
    try:
        V.assert_video_precision_available(REPO, model_kind="pipeline")
        res["gate"] = "admitted"
    except Exception as e:  # noqa: BLE001
        res["gate"] = "refused: " + str(e)[:500]
        res["verdict"] = "refused_before_download"
        raise SystemExit
    eng = V.VideoBackend()
    phase[0] = "load"
    t0 = time.time()
    eng.begin_load(REPO, local_files_only=False)
    while True:
        p = eng.load_progress() or {}
        if p.get("phase") == "ready":
            break
        if p.get("phase") == "error":
            res["load_error"] = str(p.get("error"))[:900]
            res["verdict"] = "refused_at_load"
            raise SystemExit
        if time.time() - t0 > 5400:
            raise TimeoutError("load")
        time.sleep(0.5)
    res["load_s"] = round(time.time() - t0, 1)
    phase[0] = "idle"
    s = eng._state
    res["state"] = {k: str(getattr(s, k, None)) for k in ("offload_policy", "denoiser_pinned", "te_streamed", "te_from_file", "transformer_quant", "text_encoder_quant", "speed_optims")}
    time.sleep(2)
    import av, io

    for i in range(a.clips):
        phase[0] = f"clip{i}"
        torch.cuda.reset_peak_memory_stats()
        t1 = time.time()
        try:
            out = eng.generate(prompt=["A red fox trots across a snowy meadow at dawn, breath steaming.", "Waves roll onto a black sand beach under a stormy sky."][i % 2],
                               width=864, height=480, num_frames=124, steps=a.steps, seed=1234 + i)
        except RuntimeError as e:
            res["clips"].append({"i": i, "refused": str(e)[:600]})
            res["verdict"] = "refused_at_render"
            raise SystemExit
        h, n, lo, hi = hashlib.sha256(), 0, 255, 0
        with av.open(io.BytesIO(out["mp4_bytes"])) as c:
            for f in c.decode(video=0):
                z = f.to_ndarray(format="rgb24")
                h.update(z.tobytes()); n += 1; lo, hi = min(lo, int(z.min())), max(hi, int(z.max()))
        res["clips"].append({"i": i, "s": round(time.time() - t1, 1), "frames": n, "sha": h.hexdigest()[:16], "range": [lo, hi],
                             "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / GB, 2)})
        Path(a.out).with_suffix(f".clip{i}.mp4").write_bytes(out["mp4_bytes"])
        print("CLIP", json.dumps(res["clips"][-1]), flush=True)
    res["verdict"] = "ok"
except SystemExit:
    pass
except BaseException as e:  # noqa: BLE001
    res["error"], res["traceback"] = repr(e)[:1500], traceback.format_exc()[-4000:]
stop.set()
res["peaks"] = {p: peaks(p) for p in dict.fromkeys(x["phase"] for x in rows)}
res["cgroup_end"] = cgroup()
res["rows"] = [[round(x["t"] - rows[0]["t"], 1), x["phase"]] + [round(x.get(k, 0), 1) for k in ("private", "wset", "commit", "torch", "gpu_shared", "avail")] for i, x in enumerate(rows) if i % 5 == 0]
Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print("ARM_RESULT", json.dumps({k: v for k, v in res.items() if k not in ("traceback", "rows")}, default=str)[:3000], flush=True)
os._exit(0)
